"""RC-DEV-LOSS. Unweighted decoupled loss (Yeh et al., ECCV 2022, Proposition 2)."""

from collections import Counter
from hashlib import sha256
import math

import numpy as np
import torch
from torch.nn import functional as F

from .attention_budget import Milestone, PreparedViews
from .train import ContrastiveSchedule


def per_anchor(first, second, temperature=.20):
    """Keep every other image as a negative. Exclude the anchor and its positive."""
    if first.ndim != 2 or first.shape != second.shape or len(first) < 2:
        raise ValueError("Expected two aligned batches of at least two images")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    n = len(first)
    vectors = F.normalize(torch.cat((first, second)), dim=1)
    logits = vectors @ vectors.T / temperature
    positions = torch.arange(2*n, device=logits.device)
    same_image = (positions % n)[:, None] == (positions % n)[None, :]
    positives = logits[positions, (positions+n) % (2*n)]
    return torch.logsumexp(logits.masked_fill(same_image, -torch.inf), 1) - positives


def train_decoupled(model, prepared, order, augmentation, device, steps=128):
    """Match NT-Xent inputs and optimizer, changing only the scalar objective."""
    stream = ContrastiveSchedule(prepared, PreparedViews((128, 192), .12, .5),
                                 batch_size=16, order_seed=order, augmentation_seed=augmentation)
    model.to(device).train()
    optimizer = torch.optim.SGD(model.parameters(), lr=.005, momentum=.9)
    trace, visits, digest = [], Counter(), sha256()
    for batch in stream.batches(steps):
        digest.update(np.asarray(batch.indices, dtype="<i8").tobytes())
        digest.update(batch.view_one.numpy().tobytes())
        digest.update(batch.view_two.numpy().tobytes())
        optimizer.zero_grad(set_to_none=True)
        first, second = model(torch.cat((batch.view_one, batch.view_two)).to(device)).chunk(2)
        loss = per_anchor(first, second).mean()
        value = loss.detach().item()
        if not math.isfinite(value):
            raise FloatingPointError(f"Nonfinite loss at step {len(trace)+1}")
        loss.backward()
        optimizer.step()
        visits.update(batch.indices)
        trace.append(value)
    return Milestone(steps, trace, dict(Counter(visits.values())), digest.hexdigest())
