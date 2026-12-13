"""Matched fourth-stage spatial kernels for the RC-DEV-KERNEL protocol."""

from copy import deepcopy

import numpy as np
import torch
from torch import nn

from .attention_budget import PreparedViews, trajectory
from .models import paired_models
from .region_retrieval import region_descriptor
from .spatial_controls import gate_readouts
from .train import ContrastiveSchedule

SIZES = {128: (128, 192), 256: (256, 384)}
READOUTS = {"A": "A", "B": "BUV", "C": "CXY"}
PREVIOUS = dict(zip("ABUV", ("N4", "Z4", "C4", "S4"), strict=True))


def outside_taps(height, width, kernel):
    """Count taps outside the feature grid, without using image content."""
    if min(height, width, kernel) < 1 or kernel % 2 == 0:
        raise ValueError("Expected a positive grid and an odd positive kernel")
    radius = kernel // 2

    def inside(length):
        return sum(max(0, length - abs(d)) for d in range(-radius, radius + 1))

    total = height * width * kernel**2
    return total - inside(height) * inside(width), total


def initial_models(seed):
    """Create A, B and C from the shared initial state, before any learning."""
    a, b = paired_models(attention_at="layer4", initialization_seed=seed,
                         hidden_dim=128, projection_dim=64)
    c = deepcopy(b)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        conv = nn.Conv2d(2, 1, 3, padding=1, bias=False)
        # Share the central uniform draws, scaling by sqrt(98 / 18).
        conv.weight.copy_(b.after_layer4.conv.weight[:, :, 2:5, 2:5] * (7 / 3))
        c.after_layer4.conv = conv
    return {"A": a, "B": b, "C": c}


def train_small_kernel(model, prepared, order_seed, augmentation_seed, device):
    """Run the same 128-step full-frame recipe as the earlier paired models."""
    schedule = ContrastiveSchedule(
        prepared, PreparedViews(SIZES[128], .12, .5), batch_size=16,
        order_seed=order_seed, augmentation_seed=augmentation_seed,
    )
    model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=.005, momentum=.9)
    point, = trajectory(model, schedule, optimizer, device=device, temperature=.20, stops=(128,))
    return point


@torch.inference_mode()
def read_fourth(model, images, geometries, arm):
    """Pool the full valid field. Return unit descriptors and gate movement counts."""
    if model.training:
        raise ValueError("Readouts require a frozen model in evaluation mode")
    if tuple(images.shape[1:]) not in {(1, *shape) for shape in SIZES.values()}:
        raise ValueError("Expected padded single-channel images at a registered size")
    net = model.backbone
    x = images.expand(-1, 3, -1, -1).contiguous()
    x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
    x = net.layer2(net.layer1(x))
    fourth = net.layer4(model.after_layer3(net.layer3(x)))
    grids = fourth.cpu().permute(0, 2, 3, 1).numpy().astype(np.float64)
    if grids.shape[1:] != (images.shape[2] // 32, images.shape[3] // 32, 512):
        raise ValueError("Unexpected fourth-stage feature shape")
    if arm == "A":
        if not isinstance(model.after_layer4, nn.Identity):
            raise ValueError("A must have no spatial gate")
        vectors = np.stack([
            region_descriptor(g, (0, 0, geo[1], geo[0]), geo, 32)
            for g, geo in zip(grids, geometries, strict=True)
        ])
        return {"A": vectors}, None
    k = {"B": 7, "C": 3}[arm]
    if model.after_layer4.conv.kernel_size != (k, k):
        raise ValueError("Mismatched spatial gate")
    weights = model.after_layer4.attention_map(fourth)[:, 0].cpu().numpy().astype(np.float64)
    rows = [gate_readouts(g, w, geo) for g, w, geo in zip(grids, weights, geometries, strict=True)]
    views, motion = map(np.stack, zip(*rows, strict=True))
    return {name: views[:, j] for j, name in enumerate(READOUTS[arm])}, motion
