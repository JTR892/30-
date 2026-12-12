"""Sixteen predeclared readouts for the RC-DEV-SEEDS comparisons."""

import numpy as np
import torch

from .region_retrieval import region_descriptor
from .spatial_controls import gate_readouts, region_readouts


# The first two original checkpoints supply the fourth-stage controls.
# A tuple describes (training recipe, network, step, readout prefix).
CHECKPOINTS = (
    ("O", "N", 128, "N128"), ("O", "Z", 128, "Z128"),
    ("O", "N", 512, "N512"), ("O", "Z", 512, "Z512"),
    ("L", "N", 128, "NL"), ("L", "Z", 128, "ZL"),
    ("T", "N", 128, "NT"), ("T", "Z", 128, "ZT"),
)
FOURTH = ("N4", "Z4", "C4", "S4")
ARMS = tuple(prefix + suffix for *_, prefix in CHECKPOINTS
             for suffix in ("DRF" if prefix in ("N128", "Z128") else "R")) + FOURTH


@torch.inference_mode()
def read_batch(model, images, geometry, areas, prefix):
    """Use one forward pass per checkpoint. Input is a padded N×1×256×384 batch."""
    net = model.backbone
    x = images.expand(-1, 3, -1, -1).contiguous()
    x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
    x = net.layer2(net.layer1(x))
    third = model.after_layer3(net.layer3(x))
    grids = third.cpu().permute(0, 2, 3, 1).numpy()
    early = prefix in ("N128", "Z128")
    masks = areas if early else areas[:, :2]
    vec, zero = region_readouts(grids, masks)
    suffixes = "DRF" if early else "DR"
    result = {prefix + key: vec[:, i] for i, key in enumerate(suffixes) if early or i == 1}
    if not early:
        return result, zero, None

    fourth = net.layer4(third)
    grids = fourth.cpu().permute(0, 2, 3, 1).numpy().astype(np.float64)
    if prefix == "N128":
        result["N4"] = np.stack([
            region_descriptor(grid, (0, 0, g[1], g[0]), g, 32)
            for grid, g in zip(grids, geometry, strict=True)
        ])
        return result, zero, None

    learned = model.after_layer4.attention_map(fourth)[:, 0].cpu().numpy().astype(np.float64)
    rows = [gate_readouts(grid, weight, g) for grid, weight, g in
            zip(grids, learned, geometry, strict=True)]
    views, motion = map(np.stack, zip(*rows))
    result.update({name: views[:, j] for j, name in enumerate(("Z4", "C4", "S4"))})
    return result, zero, motion
