"""RC-DEV-PLACE. Move a matched spatial gate or fuse two normalized readouts."""

import numpy as np
import torch
from torch import nn

from .attention_budget import PreparedViews, trajectory
from .gate_learning import original_pair
from .region_retrieval import region_descriptor
from .spatial_controls import displace, field_areas, gate_readouts
from .train import ContrastiveSchedule


class StageTwoModel(nn.Module):
    """C inherits the exact backbone, gate and projector initialization of B."""

    def __init__(self, seed):
        super().__init__()
        _, original = original_pair(seed)
        self.backbone = original.backbone
        self.after_layer2 = original.after_layer4
        self.projector = original.projector

    def second(self, x):
        net = self.backbone
        x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
        return net.layer2(net.layer1(x))

    def fourth(self, gated):
        return self.backbone.layer4(self.backbone.layer3(gated))

    def encode(self, x):
        grid = self.fourth(self.after_layer2(self.second(x)))
        return self.backbone.avgpool(grid).flatten(1)

    def forward(self, images):
        return self.projector(self.encode(images))


def train_stage_two(model, prepared, order, augmentation, device, *, steps=128):
    """Use the same views and terminal training loss as the A/B trajectories."""
    schedule = ContrastiveSchedule(
        prepared, PreparedViews((128, 192), .12, .5), batch_size=16,
        order_seed=order, augmentation_seed=augmentation,
    )
    model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=.005, momentum=.9)
    point, = trajectory(model, schedule, optimizer, device=device,
                        temperature=.20, stops=(steps,))
    return point


def equal_fusion(second, fourth):
    """Join unit rows so each branch contributes half the squared distance."""
    return np.concatenate((second, fourth), axis=1) / np.sqrt(2.)


def _pool(grid, fields, stride):
    return np.stack([
        region_descriptor(g, (0, 0, geo[1], geo[0]), geo, stride)
        for g, geo in zip(grid, fields, strict=True)
    ])


def _array(grid):
    return grid.cpu().permute(0, 2, 3, 1).numpy().astype(np.float64)


@torch.inference_mode()
def baseline_readouts(model, images, fields, *, gated):
    """Return A/E or B/D and the B/D within-model controls on whole images."""
    if model.training:
        raise ValueError("Readouts require frozen batch normalization")
    x = images.expand(-1, 3, -1, -1)
    net = model.backbone
    x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
    second = net.layer2(net.layer1(x))
    fourth = net.layer4(net.layer3(second))
    low = _pool(_array(second), fields, 8)
    grid = _array(fourth)
    if not gated:
        high = _pool(grid, fields, 32)
        return {"A": high, "E": equal_fusion(low, high)}, None
    maps = model.after_layer4.attention_map(fourth)[:, 0].cpu().numpy().astype(np.float64)
    values, counts = zip(*(gate_readouts(g, alpha, geo)
                           for g, alpha, geo in zip(grid, maps, fields, strict=True)))
    vectors = {}
    for i, suffix in enumerate(("", "0", "s")):
        high = np.stack([v[i] for v in values])
        vectors["B" + suffix] = high
        vectors["D" + suffix] = equal_fusion(low, high)
    return vectors, np.asarray(counts)


def stage_two_controls(maps, fields):
    """Use an area-weighted constant and a permutation within equal-area cells."""
    constants, shifted, counts = [], [], []
    for alpha, geo in zip(maps, fields, strict=True):
        areas = field_areas(alpha.shape, geo[2:], 8)
        constants.append(np.average(alpha.astype(np.float64), weights=areas))
        shifted_map, moved = displace(alpha, areas)
        shifted.append(shifted_map)
        counts.append((np.count_nonzero(areas), moved, np.count_nonzero(alpha != shifted_map)))
    return (np.asarray(constants, dtype=maps.dtype)[:, None, None, None],
            np.stack(shifted)[:, None], np.asarray(counts))


@torch.inference_mode()
def stage_two_readouts(model, images, fields):
    """Change only the stage-two weights before replaying the two downstream stages."""
    if model.training:
        raise ValueError("Readouts require frozen batch normalization")
    grid = model.second(images.expand(-1, 3, -1, -1))
    alpha = model.after_layer2.attention_map(grid)
    constant, shifted, counts = stage_two_controls(alpha[:, 0].cpu().numpy(), fields)
    weights = (alpha, torch.as_tensor(constant, device=images.device),
               torch.as_tensor(shifted, device=images.device))
    result = {name: _pool(_array(model.fourth(grid * gate)), fields, 32)
              for name, gate in zip(("C", "C0", "Cs"), weights, strict=True)}
    return result, counts
