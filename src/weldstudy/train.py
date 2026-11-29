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


class ContrastiveSchedule:
    """Fixed-order batches with a checkpointable position and augmentation RNG."""

    def __init__(self, dataset, transform, *, batch_size, order_seed, augmentation_seed):
        if not 2 <= batch_size <= len(dataset):
            raise ValueError("Require 2 <= batch_size <= dataset size")
        self.dataset = dataset
        self.transform = transform
        self.batch_size = batch_size
        order_rng = torch.Generator().manual_seed(order_seed)
        self.order = torch.randperm(len(dataset), generator=order_rng, device="cpu").tolist()
        self.augmentation_rng = torch.Generator().manual_seed(augmentation_seed)
        self.next_step = 0

    def batches(self, steps: int) -> Iterator[ContrastiveBatch]:
        if steps < 1:
            raise ValueError("Require at least one step")
        for _ in range(steps):
            start = self.next_step * self.batch_size
            indices = tuple(self.order[(start + i) % len(self.order)] for i in range(self.batch_size))
            first, second = zip(*(self.transform.pair(self.dataset[i], self.augmentation_rng) for i in indices))
            self.next_step += 1
            yield ContrastiveBatch(indices, torch.stack(first), torch.stack(second))

    def state_dict(self) -> dict:
        """Save the cursor after the corresponding optimizer updates succeed."""
        return {"next_step": self.next_step, "order": self.order.copy(),
                "augmentation_rng": self.augmentation_rng.get_state()}

    def load_state_dict(self, state):
        if state["order"] != self.order or state["next_step"] < 0:
            raise ValueError("Checkpoint batch schedule differs")
        self.augmentation_rng.set_state(state["augmentation_rng"])
        self.next_step = state["next_step"]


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
    schedule = ContrastiveSchedule(
        dataset, transform, batch_size=batch_size, order_seed=order_seed, augmentation_seed=augmentation_seed,
    )
    yield from schedule.batches(steps)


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
