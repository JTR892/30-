"""Symmetric NT-Xent for aligned batches of projected views."""

import math

import torch
from torch import Tensor
from torch.nn import functional as F


def nt_xent(view_one: Tensor, view_two: Tensor, temperature: float) -> Tensor:
    """Average all 2B anchor losses, including each positive in its denominator."""
    if view_one.ndim != 2 or view_one.shape != view_two.shape or len(view_one) < 2:
        raise ValueError("Pass aligned [B, D] views with at least two original samples")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive and finite")

    batch_size = len(view_one)
    embeddings = F.normalize(torch.cat((view_one, view_two)), dim=1)
    logits = (embeddings @ embeddings.T) / temperature
    anchors = torch.arange(2 * batch_size, device=logits.device)
    self_match = anchors[:, None] == anchors[None, :]
    positives = (anchors + batch_size) % (2 * batch_size)
    return F.cross_entropy(logits.masked_fill(self_match, -torch.inf), positives)
