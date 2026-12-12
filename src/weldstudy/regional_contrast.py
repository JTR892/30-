"""Matched image and image-only region contrast for RC-DEV-SEEDS."""

from collections import Counter
from hashlib import sha256

import numpy as np
import torch

from .attention_budget import Milestone
from .augment import RadiographViews
from .contrast_region import contrast_region_weights
from .contrastive import nt_xent


def training_region(image):
    """Map the reference-free R selector on the readout canvas to the 4 by 6 grid."""
    canvas = (256, 384)
    pixels = RadiographViews(canvas, 0, 0).prepare(image)[0].numpy()
    scale = min(size / n for size, n in zip(canvas, image.shape))
    h, w = (max(1, round(n * scale)) for n in image.shape)
    bounds = ((256 - h) // 2, (384 - w) // 2, h, w)
    areas, stats = contrast_region_weights(pixels, bounds, stride=64)
    return torch.as_tensor(areas[1], dtype=torch.float32), bool(stats[3])


def aligned_batches(schedule, regions, steps):
    """Replay the two CPU variates per view without consuming extra training draws."""
    mirror = torch.Generator().set_state(schedule.augmentation_rng.get_state())
    for batch in schedule.batches(steps):
        # The schedule augments the two views of each image in succession.
        flags = [torch.rand(2, generator=mirror)[0] for _ in range(2 * len(batch.indices))]
        flags = torch.stack(flags).reshape(-1, 2).T.reshape(-1)
        if not torch.equal(mirror.get_state(), schedule.augmentation_rng.get_state()):
            raise RuntimeError("Mismatch in flip and brightness random streams")
        areas = regions[list(batch.indices)].repeat(2, 1, 1)
        flipped = flags < schedule.transform.flip_probability
        yield batch, torch.where(flipped[:, None, None], areas.flip(-1), areas)


def global_and_local(model, images, areas):
    """One backbone pass, two pooling operators and one shared projection head."""
    net = model.backbone
    x = net.maxpool(net.relu(net.bn1(net.conv1(images))))
    x = net.layer2(net.layer1(x))
    x = model.after_layer3(net.layer3(x))
    grid = model.after_layer4(net.layer4(x))
    full = net.avgpool(grid).flatten(1)
    weights = areas / areas.sum((1, 2), keepdim=True)
    local = (grid * weights[:, None]).sum((2, 3))
    return model.projector(full), model.projector(local)


def regional_trajectory(model, schedule, optimizer, regions, *, device, steps=128):
    """Train on the mean of two NT-Xent losses. Preserve the paired input trace."""
    model.train()
    losses = []
    components = []
    seen = Counter()
    digest = sha256()
    for batch, areas in aligned_batches(schedule, regions, steps):
        digest.update(np.asarray(batch.indices, dtype="<i8").tobytes())
        digest.update(batch.view_one.numpy().tobytes())
        digest.update(batch.view_two.numpy().tobytes())
        optimizer.zero_grad(set_to_none=True)
        images = torch.cat((batch.view_one, batch.view_two)).to(device)
        full, local = global_and_local(model, images, areas.to(device))
        pair = torch.stack([nt_xent(*x.chunk(2), temperature=.2) for x in (full, local)])
        loss = pair.mean()
        components.append(pair.detach().cpu().tolist())
        losses.append(loss.detach().item())
        if not np.isfinite(losses[-1]):
            raise FloatingPointError(f"Non-finite regional loss at step {len(losses)}")
        loss.backward()
        optimizer.step()
        seen.update(batch.indices)
    return Milestone(steps, losses, dict(Counter(seen.values())), digest.hexdigest()), components
