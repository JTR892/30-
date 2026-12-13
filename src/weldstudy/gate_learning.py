"""RC-DEV-LEARN: preserve the spatial derivative while holding the kernel fixed."""

import numpy as np
import torch
from torch.nn import functional as nnf

from .attention_budget import PreparedViews, trajectory
from .models import paired_models
from .region_retrieval import region_descriptor
from .train import ContrastiveSchedule


def original_pair(seed):
    return paired_models(attention_at="layer4", hidden_dim=128, projection_dim=64,
                         initialization_seed=seed)


def fixed_kernel_model(seed):
    """F starts from exactly B. Only the convolution weights cease to be variables."""
    model = original_pair(seed)[1]
    model.after_layer4.conv.weight.requires_grad_(False)
    return model


def train_fixed(model, images, order, augmentation, device, *, steps=128):
    """Use the registered O schedule without changing momentum, batch norm or augmentation."""
    schedule = ContrastiveSchedule(
        images, PreparedViews((128, 192), .12, .5), batch_size=16,
        order_seed=order, augmentation_seed=augmentation,
    )
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=.005, momentum=.9)
    point, = trajectory(model, schedule, optimizer, device=device, temperature=.20, stops=(steps,))
    return point


@torch.inference_mode()
def stage_four(model, images):
    """Map B x 1 input planes to the final pre-gate feature grid."""
    if model.training:
        raise ValueError("The running batch statistics must be frozen")
    net = model.backbone
    x = images.expand(-1, 3, -1, -1).contiguous()
    x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
    return net.layer4(model.after_layer3(net.layer3(net.layer2(net.layer1(x)))))


@torch.inference_mode()
def spatial_maps(model, grid, arm, initial=None):
    """R changes the kernel of B at readout, leaving the backbone untouched."""
    if arm == "A":
        return {"A": None}
    maps = {arm: model.after_layer4.attention_map(grid)[:, 0]}
    if arm == "B":
        pooled = torch.stack((grid.mean(dim=1), grid.amax(dim=1)), dim=1)
        maps["R"] = nnf.conv2d(pooled, initial, padding=3)[:, 0].sigmoid()
    return maps


def resolve(grid, weights, geometries):
    """Pool using the valid part of each cell, exactly as in the earlier whole-field fit."""
    out = {}
    for arm, alpha in weights.items():
        data = grid if alpha is None else grid * alpha[..., None]
        out[arm] = np.stack([
            region_descriptor(cells, (0, 0, geo[1], geo[0]), geo, 32)
            for cells, geo in zip(data, geometries, strict=True)
        ])
    return out


@torch.inference_mode()
def clean_readouts(model, images, geometries, arm, initial=None):
    grid = stage_four(model, images)
    maps = spatial_maps(model, grid, arm, initial)
    weights = {k: v.cpu().numpy().astype(np.float64) for k, v in maps.items() if v is not None}
    x = grid.cpu().permute(0, 2, 3, 1).numpy().astype(np.float64)
    return resolve(x, weights or {"A": None}, geometries), weights
