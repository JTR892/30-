"""Paired training duration and fixed-view evaluation for RC-DEV-BUDGET."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import torch
from torch.nn import functional as F

from .augment import RadiographViews
from .train import ContrastiveSchedule, train_encoder


class PreparedViews(RadiographViews):
    """Images have already been scaled and padded without augmentation."""

    def pair(self, image, rng):
        return self._augment(image, rng), self._augment(image, rng)


@dataclass
class Milestone:
    step: int
    losses: list[float]
    exposure_histogram: dict[int, int]
    view_digest: str


def trajectory(model, schedule, optimizer, *, device, temperature, stops=(128, 512)):
    """Yield cumulative traces without resetting order, augmentation RNG or SGD."""
    exposures = Counter()
    losses = []
    digest = sha256()

    def batches(steps):
        for batch in schedule.batches(steps):
            digest.update(np.asarray(batch.indices, dtype="<i8").tobytes())
            digest.update(batch.view_one.numpy().tobytes())
            digest.update(batch.view_two.numpy().tobytes())
            yield batch

    for step in stops:
        part = train_encoder(model, batches(step - len(losses)), optimizer,
                             temperature=temperature, device=device)
        exposures.update(part.exposures)
        losses.extend(part.losses)
        yield Milestone(step, losses.copy(), dict(Counter(exposures.values())), digest.hexdigest())


VIEW_SEEDS = ((6101, 6102), (6201, 6202))


def per_image_loss(first, second, temperature):
    """Average the two NT-Xent anchor losses of each original image."""
    n = len(first)
    vectors = F.normalize(torch.cat((first, second)), dim=1)
    logits = vectors @ vectors.T / temperature
    logits.fill_diagonal_(-torch.inf)
    matches = (torch.arange(2 * n, device=logits.device) + n) % (2 * n)
    return F.cross_entropy(logits, matches, reduction="none").reshape(2, n).mean(dim=0)


@torch.inference_mode()
def fixed_losses(model, prepared, *, device, batch_size=16, temperature=.2):
    """Return two fixed-view losses per image in the original roster order.

    Pad the last negative pool to a full batch using the same circular order as
    training. Discard padded anchor losses so each original counts exactly once.
    """
    model.eval()
    result = np.empty((len(VIEW_SEEDS), len(prepared)), dtype=np.float64)
    transform = PreparedViews((128, 192), .12, .5)
    for repeat, (order, aug) in enumerate(VIEW_SEEDS):
        schedule = ContrastiveSchedule(prepared, transform, batch_size=batch_size,
                                       order_seed=order, augmentation_seed=aug)
        for start, batch in zip(range(0, len(prepared), batch_size),
                                schedule.batches((len(prepared)+batch_size-1)//batch_size),
                                strict=True):
            x = torch.cat((batch.view_one, batch.view_two)).to(device)
            a, b = model(x).chunk(2)
            values = per_image_loss(a, b, temperature).cpu().numpy()
            count = min(batch_size, len(prepared)-start)
            result[repeat, list(batch.indices[:count])] = values[:count]
    return result
