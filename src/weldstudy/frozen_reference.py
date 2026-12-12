"""RC-DEV-PRE. One frozen ResNet18, two input scales and three identical fields."""

import numpy as np
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from .contrast_region import contrast_region_weights
from .spatial_controls import region_readouts

WEIGHTS = ResNet18_Weights.IMAGENET1K_V1
ARMS = ("P1", "P2", "P3", "U1", "U2", "U3")
SHAPE = (256, 384)


def frozen_stage3(state_dict):
    """Load the complete published state strictly, then stop at layer3."""
    model = resnet18(weights=None)
    model.load_state_dict(state_dict, strict=True)
    stage = nn.Sequential(model.conv1, model.bn1, model.relu, model.maxpool,
                          model.layer1, model.layer2, model.layer3)
    return stage.eval().requires_grad_(False)


def input_batch(gray, *, standardized):
    """Map N×1×H×W unit canvases to RGB, keeping the padding and full field."""
    rgb = gray.expand(-1, 3, -1, -1).contiguous()
    if standardized:
        transform = WEIGHTS.transforms()
        mean = gray.new_tensor(transform.mean).view(1, 3, 1, 1)
        std = gray.new_tensor(transform.std).view(1, 3, 1, 1)
        rgb = (rgb - mean) / std
    return rgb


def fields(gray, bounds):
    """Use one gray-scale mask for both input scales, before normalization."""
    records = [contrast_region_weights(image[0].numpy(), rect, stride=16)
               for image, rect in zip(gray, bounds, strict=True)]
    areas, stats = zip(*records)
    return np.stack(areas), np.stack(stats)


@torch.inference_mode()
def extract(stage, gray, areas, *, device, batch_size):
    """Return N×6×256 unit vectors and N×2×2 local fallback indicators.

    The input batch and pixel-count fields are on CPU. The backbone alone
    runs on the selected device. Each scale uses the same pooling function.
    """
    stage = stage.to(device)
    vectors, fallbacks = [], []
    for start in range(0, len(gray), batch_size):
        batch = slice(start, start + batch_size)
        rows, flags = [], []
        for standardized in (True, False):
            x = input_batch(gray[batch], standardized=standardized)
            grid = stage(x.to(device)).cpu().permute(0, 2, 3, 1).numpy()
            vect, zero = region_readouts(grid, areas[batch])
            rows.append(vect)
            flags.append(zero)
        vectors.append(np.concatenate(rows, axis=1))
        fallbacks.append(np.stack(flags, axis=1))
    return np.concatenate(vectors), np.concatenate(fallbacks)
