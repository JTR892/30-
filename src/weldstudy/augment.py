"""Image-only preprocessing and two-view construction for uint16 arrays."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F


def uint16_to_unit(image: np.ndarray) -> Tensor:
    """Convert the full uint16 range to float32 [0, 1] before any resizing."""
    if image.ndim != 2 or image.dtype != np.uint16:
        raise ValueError("Expected a two-dimensional uint16 array")
    return torch.from_numpy(image.astype(np.float32)).div_(65535).unsqueeze(0)


@dataclass(frozen=True)
class RadiographViews:
    """Fit the full field into a fixed canvas and sample two independent views."""

    size: tuple[int, int]
    brightness_jitter: float
    flip_probability: float

    def __post_init__(self) -> None:
        if min(self.size) < 1:
            raise ValueError("Canvas dimensions must be positive")
        if not 0 <= self.brightness_jitter <= 1 or not 0 <= self.flip_probability <= 1:
            raise ValueError("Brightness jitter and flip probability must be in [0, 1]")

    def prepare(self, image: np.ndarray) -> Tensor:
        pixels = uint16_to_unit(image)
        height, width = image.shape
        target_height, target_width = self.size
        scale = min(target_height / height, target_width / width)
        resized_height = max(1, round(height * scale))
        resized_width = max(1, round(width * scale))
        pixels = F.interpolate(
            pixels.unsqueeze(0),
            size=(resized_height, resized_width),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        ).squeeze(0)
        top = (target_height - resized_height) // 2
        left = (target_width - resized_width) // 2
        return F.pad(pixels, (
            left, target_width - resized_width - left,
            top, target_height - resized_height - top,
        ))

    def _augment(self, pixels: Tensor, rng: torch.Generator) -> Tensor:
        flip, jitter = torch.rand(2, generator=rng, device="cpu").tolist()
        if flip < self.flip_probability:
            pixels = pixels.flip(-1)
        gain = 1 + (2 * jitter - 1) * self.brightness_jitter
        return (pixels * gain).clamp(0, 1).expand(3, -1, -1)

    def pair(self, image: np.ndarray, rng: torch.Generator) -> tuple[Tensor, Tensor]:
        pixels = self.prepare(image)
        return self._augment(pixels, rng), self._augment(pixels, rng)

    def evaluation(self, image: np.ndarray) -> Tensor:
        return self.prepare(image).expand(3, -1, -1)
