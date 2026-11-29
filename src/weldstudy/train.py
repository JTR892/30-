"""Matched contrastive batches and optimizer updates."""

import math
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.optim import Optimizer

from .augment import RadiographViews
from .contrastive import nt_xent
from .masked_data import MaskedArrayDataset


@dataclass(frozen=True)
class ContrastiveBatch:
    indices: tuple[int, ...]
    view_one: Tensor
    view_two: Tensor


@dataclass
class TrainingTrace:
    losses: list[float]
    exposures: dict[int, int]


def contrastive_batches(
    dataset: MaskedArrayDataset,
    transform: RadiographViews,
    *,
    batch_size: int,
    steps: int,
    order_seed: int,
    augmentation_seed: int,
) -> Iterator[ContrastiveBatch]:
    """Cycle through one seeded order, keeping the final samples in full batches."""
    if not 2 <= batch_size <= len(dataset) or steps < 1:
        raise ValueError("Require at least one step and 2 <= batch_size <= dataset size")
    order_rng = torch.Generator().manual_seed(order_seed)
    augmentation_rng = torch.Generator().manual_seed(augmentation_seed)
    order = torch.randperm(len(dataset), generator=order_rng, device="cpu").tolist()
    for step in range(steps):
        indices = tuple(order[(step * batch_size + i) % len(order)] for i in range(batch_size))
        first, second = zip(*(transform.pair(dataset[i], augmentation_rng) for i in indices))
        yield ContrastiveBatch(indices, torch.stack(first), torch.stack(second))


def train_encoder(
    model: nn.Module,
    batches: Iterable[ContrastiveBatch],
    optimizer: Optimizer,
    *,
    temperature: float,
    device: torch.device,
) -> TrainingTrace:
    """Train an already placed model and count images in completed updates."""
    model.train()
    losses = []
    exposures: Counter[int] = Counter()
    for batch in batches:
        optimizer.zero_grad(set_to_none=True)
        images = torch.cat((batch.view_one, batch.view_two)).to(device)
        view_one, view_two = model(images).chunk(2)
        loss = nt_xent(view_one, view_two, temperature)
        value = loss.detach().item()
        if not math.isfinite(value):
            raise FloatingPointError(f"Non-finite contrastive loss at step {len(losses) + 1}")
        loss.backward()
        optimizer.step()
        losses.append(value)
        exposures.update(batch.indices)
    return TrainingTrace(losses, dict(exposures))
