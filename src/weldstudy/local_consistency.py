"""The nominal layer-3 correspondence objective for the weld development experiment."""

import torch
from torch import Tensor
from torch.nn import functional as F


def layer3_valid_mask(
    native_size: tuple[int, int],
    canvas_size: tuple[int, int],
    *,
    flipped: bool,
) -> Tensor:
    """Return valid 16-stride tile centers in canonical, unflipped grid order."""
    height, width = native_size
    canvas_height, canvas_width = canvas_size
    scale = min(canvas_height / height, canvas_width / width)
    fit_height = max(1, round(height * scale))
    fit_width = max(1, round(width * scale))
    top = (canvas_height - fit_height) // 2
    left = (canvas_width - fit_width) // 2
    if flipped:
        left = canvas_width - left - fit_width
    rows = torch.arange(8, canvas_height, 16)[:, None]
    columns = torch.arange(8, canvas_width, 16)[None, :]
    inside = (top <= rows) & (rows < top + fit_height)
    mask = inside & (left <= columns) & (columns < left + fit_width)
    return mask.flip([-1]) if flipped else mask


def local_alignment_loss(layer3: Tensor, flipped: Tensor, common_valid: Tensor) -> Tensor:
    """Compute one equally weighted loss per image for paired views.

    layer3 contains the first B views followed by the second B, in NCHW order.
    flipped holds the 2B augmentation flags. common_valid is the intersection
    of each pair's canonical masks, with at least one valid cell per image.
    """
    canonical = torch.where(flipped[:, None, None, None], layer3.flip([-1]), layer3)
    first, second = canonical.chunk(2)
    distances = 1 - F.cosine_similarity(first, second, dim=1, eps=1e-8)
    per_image = (distances * common_valid).sum(dim=(1, 2)) / common_valid.sum(dim=(1, 2))
    return per_image.mean()
