"""Read native second, third and fourth ResNet stages with no weight update."""
import numpy as np
import torch

from .gate_learning import spatial_maps
from .region_retrieval import region_descriptor
from .spatial_controls import field_areas

READS = {"A": ("A2", "A3", "A4"), "B": ("B2", "B3", "B4p", "B4", "R4"),
         "F": ("F2", "F3", "F4p", "F4")}
DEPTH = sum(READS.values(), ())
DETAIL = READS["A"] + READS["B"]


def stride(name):
    return {2: 8, 3: 16, 4: 32}[int(name[1])]


@torch.inference_mode()
def native(model, images, arm, initial=None):
    """Return layer maps and their native scalar gates separately."""
    if model.training:
        raise ValueError("Frozen BatchNorm statistics required")
    net = model.backbone
    x = images.expand(-1, 3, -1, -1).contiguous()
    x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
    l2 = net.layer2(net.layer1(x))
    l3 = model.after_layer3(net.layer3(l2))
    l4 = net.layer4(l3)
    alpha = spatial_maps(model, l4, arm, initial)
    weights = {a+'4': v.cpu().numpy() for a, v in alpha.items() if v is not None}
    grids = {arm+str(k): v.cpu().numpy() for k, v in enumerate([l2, l3, l4], 2)}
    return grids, weights


def descriptors(grids, weights, fields, arm):
    """Compute whole-field clean descriptors using the historical arithmetic."""
    result = {}
    for name in READS[arm]:
        x = grids[arm+name[1]].transpose(0, 2, 3, 1).astype(np.float64)
        if name in weights:
            x *= weights[name][..., None]
        result[name] = np.stack([
            region_descriptor(grid, (0, 0, geo[1], geo[0]), geo, stride(name))
            for grid, geo in zip(x, fields, strict=True)
        ])
    return result


def intervention_vectors(grids, weights, bounds, arm):
    """All views in this batch have one image geometry. Use float64 reductions."""
    out = {}
    for name in READS[arm]:
        v = grids[arm+name[1]]
        mass = field_areas(v.shape[2:], bounds, stride(name)).astype(np.float64)
        if name in weights:
            pooled = np.einsum("nchw,nhw->nc", v, mass * weights[name], dtype=np.float64)
        else:
            pooled = np.einsum("nchw,hw->nc", v, mass, dtype=np.float64)
        out[name] = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
    return out
