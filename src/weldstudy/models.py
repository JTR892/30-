"""ResNet18 encoders for the spatial attention comparison."""

from copy import deepcopy
from typing import Literal

import torch
from torch import Tensor, nn
from torchvision.models import ResNet18_Weights, resnet18

AttentionPosition = Literal["layer3", "layer4"]
FEATURE_DIM = 512


class SpatialGate(nn.Module):
    """CBAM spatial equation (Woo et al., 2018, Eq. 3)."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def attention_map(self, features: Tensor) -> Tensor:
        mean = features.mean(dim=1, keepdim=True)
        maximum = features.amax(dim=1, keepdim=True)
        return self.conv(torch.cat((mean, maximum), dim=1)).sigmoid()

    def forward(self, features: Tensor) -> Tensor:
        return features * self.attention_map(features)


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
) -> tuple[SimCLRModel, SimCLRModel]:
    """Initialize the shared parameters once, then give each model its own copy."""
    if attention_at not in ("layer3", "layer4"):
        raise ValueError("attention_at must be layer3 or layer4")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(initialization_seed)
        baseline = SimCLRModel(hidden_dim, projection_dim, weights)
        attention = deepcopy(baseline)
        if attention_at == "layer3":
            attention.after_layer3 = SpatialGate()
        else:
            attention.after_layer4 = SpatialGate()
    return baseline, attention
