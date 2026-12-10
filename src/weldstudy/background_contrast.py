"""A whole-field input with an explicit local gray-level residual."""

import torch
from torch.nn import functional as F


def resized_valid_mask(image_shape, canvas_shape):
    """Return the valid rectangle of the centered radiograph letterbox."""
    height, width = image_shape
    rows, columns = canvas_shape
    scale = min(rows / height, columns / width)
    fitted_rows = max(1, round(height * scale))
    fitted_columns = max(1, round(width * scale))
    top = (rows - fitted_rows) // 2
    left = (columns - fitted_columns) // 2
    mask = torch.zeros((1, rows, columns), dtype=torch.float32)
    mask[:, top:top + fitted_rows, left:left + fitted_columns] = 1
    return mask


def background_contrast_channels(gray, valid, *, window, gain=4.0):
    """Keep two gray channels and add a signed, padding-aware local residual."""
    radius = window // 2

    def mean_box(values):
        horizontal = F.avg_pool2d(values, (1, window), stride=1, padding=(0, radius))
        return F.avg_pool2d(horizontal, (window, 1), stride=1, padding=(radius, 0))

    support = mean_box(valid).clamp_min(1 / (window * window))
    background = mean_box(gray * valid) / support
    residual = (gain * (gray - background)).clamp(-1, 1) * valid
    return torch.cat((gray, gray, residual), dim=1)
