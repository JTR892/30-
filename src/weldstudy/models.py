"""ResNet18 encoders for the spatial attention comparison."""

from copy import deepcopy
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18

AttentionPosition = Literal["layer3", "layer4"]
SpatialPadding = Literal["zeros", "replicate"]
GradientDescriptor = Literal["energy", "coherence"]
LocalFusion = Literal["multiply", "add"]
FEATURE_DIM = 512
LAYER3_FEATURE_DIM = 256


def gradient_descriptor(maps: Tensor, mode: GradientDescriptor) -> Tensor:
    """Describe local derivative strength or squared directional coherence."""
    horizontal = F.pad(maps, (1, 1, 0, 0), mode="replicate")
    vertical = F.pad(maps, (0, 0, 1, 1), mode="replicate")
    dx = 0.5 * (horizontal[..., 2:] - horizontal[..., :-2])
    dy = 0.5 * (vertical[..., 2:, :] - vertical[..., :-2, :])

    def local_average(values):
        return F.avg_pool2d(values, kernel_size=3, stride=1, padding=1, count_include_pad=False)

    xx, yy = local_average(dx.square()), local_average(dy.square())
    trace = xx + yy
    if mode == "energy":
        return trace / (trace + 0.01)
    xy = local_average(dx * dy)
    return ((xx - yy).square() + 4 * xy.square()) / (trace + 0.01).square()


class SpatialGate(nn.Module):
    """CBAM spatial equation (Woo et al., 2018, Eq. 3)."""

    def __init__(
        self, *, padding_mode: SpatialPadding = "zeros", mean_centered: bool = False,
        local_contrast: bool = False, gradient: GradientDescriptor | None = None,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, padding_mode=padding_mode, bias=False)
        self.mean_centered = mean_centered
        self.local_contrast = local_contrast
        self.gradient = gradient

    def attention_map(self, features: Tensor) -> Tensor:
        mean = features.mean(dim=1, keepdim=True)
        maximum = features.amax(dim=1, keepdim=True)
        pooled = torch.cat((mean, maximum), dim=1)
        if self.local_contrast:
            pooled = pooled - F.avg_pool2d(pooled, kernel_size=3, stride=1, padding=1,
                                          count_include_pad=False)
        if self.gradient is not None:
            pooled = gradient_descriptor(pooled, self.gradient)
        weights = self.conv(pooled).sigmoid()
        if self.mean_centered:
            return 1 + (weights - weights.mean(dim=(-2, -1), keepdim=True))
        return weights

    def forward(self, features: Tensor) -> Tensor:
        return features * self.attention_map(features)


class LocalBottleneck(nn.Module):
    """Two local branches with multiplicative or additive residual fusion."""

    def __init__(self, channels: int, bottleneck_channels: int, combine: LocalFusion) -> None:
        super().__init__()
        if combine not in ("multiply", "add"):
            raise ValueError("combine must be multiply or add")
        self.combine = combine
        self.left = self.local_branch(channels, bottleneck_channels)
        self.right = self.local_branch(channels, bottleneck_channels)
        self.expand = nn.Sequential(
            nn.Conv2d(bottleneck_channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    @staticmethod
    def local_branch(channels: int, width: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(channels, width, kernel_size=1, bias=False),
            nn.Conv2d(width, width, kernel_size=3, padding=1, groups=width, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(),
        )

    def forward(self, features: Tensor) -> Tensor:
        left = self.left(features)
        right = self.right(features)
        fused = left * right if self.combine == "multiply" else 0.5 * (left + right)
        return features + 0.1 * self.expand(fused)


class SimCLRModel(nn.Module):
    """Expose pooled features through encode and loss projections through forward."""

    def __init__(
        self,
        hidden_dim: int,
        projection_dim: int,
        weights: ResNet18_Weights | None = None,
    ) -> None:
        super().__init__()
        self.backbone = resnet18(weights=weights)
        self.backbone.fc = nn.Identity()
        self.after_layer3 = nn.Identity()
        self.after_layer4 = nn.Identity()
        self.projector = nn.Sequential(
            nn.Linear(FEATURE_DIM, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, projection_dim),
        )

    def encode(self, images: Tensor) -> Tensor:
        backbone = self.backbone
        features = backbone.maxpool(backbone.relu(backbone.bn1(backbone.conv1(images))))
        features = backbone.layer1(features)
        features = backbone.layer2(features)
        features = self.after_layer3(backbone.layer3(features))
        features = self.after_layer4(backbone.layer4(features))
        return backbone.avgpool(features).flatten(1)

    def forward(self, images: Tensor) -> Tensor:
        return self.projector(self.encode(images))


def paired_models(
    *,
    attention_at: AttentionPosition,
    hidden_dim: int,
    projection_dim: int,
    initialization_seed: int,
    weights: ResNet18_Weights | None = None,
    padding_mode: SpatialPadding = "zeros",
    mean_centered: bool = False,
    local_contrast: bool = False,
    gradient: GradientDescriptor | None = None,
) -> tuple[SimCLRModel, SimCLRModel]:
    """Initialize the shared parameters once, then give each model its own copy."""
    if attention_at not in ("layer3", "layer4"):
        raise ValueError("attention_at must be layer3 or layer4")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(initialization_seed)
        baseline = SimCLRModel(hidden_dim, projection_dim, weights)
        attention = deepcopy(baseline)
        gate = SpatialGate(padding_mode=padding_mode, mean_centered=mean_centered,
                           local_contrast=local_contrast, gradient=gradient)
        setattr(attention, f"after_{attention_at}", gate)
    return baseline, attention


def attach_local_bottleneck(
    model: SimCLRModel,
    *,
    combine: LocalFusion,
    initialization_seed: int,
    bottleneck_channels: int = 32,
) -> SimCLRModel:
    """Add a stage-three local residual branch without reseeding the caller."""
    if not isinstance(model.after_layer3, nn.Identity):
        raise ValueError("The model already has a stage-three module")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(initialization_seed)
        local = LocalBottleneck(LAYER3_FEATURE_DIM, bottleneck_channels, combine)
    model.after_layer3 = local.to(next(model.parameters())).train(model.training)
    return model
