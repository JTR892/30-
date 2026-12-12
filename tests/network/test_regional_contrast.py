from copy import deepcopy
import unittest

import numpy as np
import torch

from weldstudy.attention_budget import PreparedViews, trajectory
from weldstudy.augment import RadiographViews
from weldstudy.contrast_region import contrast_region_weights
from weldstudy.models import paired_models
from weldstudy.regional_contrast import (
    aligned_batches, global_and_local, regional_trajectory, training_region,
)
from weldstudy.train import ContrastiveSchedule


class RegionalContrastTests(unittest.TestCase):
    def setUp(self):
        self.data = torch.rand((7, 1, 128, 192), generator=torch.Generator().manual_seed(127))
        self.areas = torch.arange(1., 169.).reshape(7, 4, 6)
        self.n, self.z = paired_models(attention_at="layer4", hidden_dim=128,
                                       projection_dim=64, initialization_seed=76)

    def schedule(self):
        return ContrastiveSchedule(self.data, PreparedViews((128, 192), .12, .5),
                                   batch_size=4, order_seed=6, augmentation_seed=87)

    def test_mask_matches_pooled_eval_grid_and_fallback(self):
        raw = np.random.default_rng(91).integers(0, 65536, (213, 371), dtype=np.uint16)
        grid, fallback = training_region(raw)
        self.assertFalse(fallback)
        h = round(213 * 384 / 371)
        image = RadiographViews((256, 384), 0, 0).prepare(raw)[0].numpy()
        masks, _ = contrast_region_weights(image, ((256 - h) // 2, 0, h, 384))
        np.testing.assert_array_equal(grid.numpy(), masks[1].reshape(4, 4, 6, 4).sum((1, 3)))
        grid, fallback = training_region(np.zeros_like(raw))
        self.assertTrue(fallback)
        self.assertEqual(grid.sum().item(), h * 384)

    def test_area_alignment_uses_the_actual_image_orientation_and_order(self):
        seen = set()
        for batch, weights in aligned_batches(self.schedule(), self.areas, 4):
            for i, image in enumerate(torch.cat((batch.view_one, batch.view_two))):
                index = batch.indices[i % len(batch.indices)]
                orig = self.data[index]
                left = torch.dist(image[:1], orig)
                right = torch.dist(image[:1], orig.flip(-1))
                seen.add(bool(left > right))
                expected = self.areas[index]
                self.assertTrue(torch.equal(weights[i], expected.flip(-1) if left > right else expected))
        self.assertEqual(seen, {False, True})

    def test_one_cell_and_uniform_pooling_share_the_projector_and_gate(self):
        x = self.data[:4].expand(-1, 3, -1, -1)
        areas = torch.ones((4, 4, 6))
        areas[1].zero_()
        areas[1, 2, 3] = 7
        for model in (self.n, self.z):
            model.eval()
            hits = []
            handle = model.after_layer4.register_forward_hook(lambda m, a, y: hits.append(y))
            full, local = global_and_local(model, x, areas)
            handle.remove()
            self.assertEqual(len(hits), 1)
            torch.testing.assert_close(full, model(x))
            torch.testing.assert_close(local[0], full[0])
            torch.testing.assert_close(local[1], model.projector(hits[0][:, :, 2, 3])[1])

    def test_paired_stream_first_loss_exposure_and_gate_update(self):
        control = deepcopy(self.z)
        gate = self.z.after_layer4.conv.weight.detach().clone()
        optimizers = [torch.optim.SGD(m.parameters(), lr=.005, momentum=.9)
                      for m in (control, self.z)]
        base = next(trajectory(control, self.schedule(), optimizers[0],
                               device="cpu", temperature=.2, stops=(3,)))
        local, parts = regional_trajectory(self.z, self.schedule(), optimizers[1],
                                           self.areas, device="cpu", steps=3)
        self.assertEqual(local.view_digest, base.view_digest)
        self.assertEqual(local.exposure_histogram, base.exposure_histogram)
        self.assertAlmostEqual(parts[0][0], base.losses[0], places=6)
        np.testing.assert_allclose(np.mean(parts, axis=1), local.losses, atol=1e-6)
        self.assertFalse(torch.equal(gate, self.z.after_layer4.conv.weight))
