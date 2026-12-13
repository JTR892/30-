import unittest

import numpy as np
import torch
from torch.nn import functional as F

from weldstudy.kernel_scale import SIZES, initial_models, outside_taps, read_fourth


class KernelScaleTest(unittest.TestCase):
    def test_grid_counts(self):
        for h, w in ((4, 6), (8, 12), (1, 1)):
            for k in (3, 7):
                mask = F.unfold(torch.ones(1, 1, h, w), k, padding=k // 2)
                self.assertEqual(outside_taps(h, w, k), (int((mask == 0).sum()), mask.numel()))
        self.assertEqual(outside_taps(4, 6, 7), (696, 1176))
        self.assertEqual(outside_taps(4, 6, 3), (56, 216))
        with self.assertRaises(ValueError):
            outside_taps(4, 6, 2)

    def test_matched_initialization_and_gradient(self):
        before = torch.random.get_rng_state()
        models = initial_models(42)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        a, b, c = models.values()
        for name, tensor in a.state_dict().items():
            for model in (b, c):
                actual = model.state_dict()[name]
                self.assertTrue(torch.equal(tensor, actual))
                self.assertNotEqual(tensor.data_ptr(), actual.data_ptr())
        wb, wc = b.after_layer4.conv.weight, c.after_layer4.conv.weight
        self.assertEqual((wb.numel(), wc.numel()), (98, 18))
        self.assertTrue(torch.equal(wc, wb[:, :, 2:5, 2:5] * (7 / 3)))
        self.assertLessEqual(float(wc.detach().abs().max()), 1 / np.sqrt(18))
        out = c(torch.rand(2, 3, 128, 192))
        out.square().mean().backward()
        for weight in (wc, c.backbone.conv1.weight, c.projector[0].weight):
            self.assertTrue(torch.isfinite(weight.grad).all())
            self.assertGreater(float(weight.grad.abs().sum()), 0)
        self.assertIsNone(wb.grad)

    @torch.no_grad()
    def test_both_scales_and_same_grid_controls(self):
        for arm, model in initial_models(17).items():
            model.eval()
            for h, w in SIZES.values():
                images = torch.rand(2, 1, h, w)
                shape = [(h, w, 0, 0, h, w)] * 2
                vectors, moved = read_fourth(model, images, shape, arm)
                direct = model.encode(images.repeat(1, 3, 1, 1))
                np.testing.assert_allclose(vectors[arm], F.normalize(direct).numpy(), atol=2e-7)
                if arm == "A":
                    self.assertIsNone(moved)
                    continue
                self.assertTrue((moved[:, 1] == (h * w // 1024)).all())
                self.assertTrue((moved[:, 2] > 0).all())
                gate = model.after_layer4
                model.after_layer4 = torch.nn.Identity()
                before = model.encode(images.repeat(1, 3, 1, 1))
                model.after_layer4 = gate
                np.testing.assert_allclose(vectors["U" if arm == "B" else "X"],
                                           F.normalize(before).numpy(), atol=2e-7)
                with self.assertRaises(ValueError):
                    read_fourth(model, images, shape, "C" if arm == "B" else "B")

    @torch.no_grad()
    def test_constant_gate_on_partial_cells(self):
        model = initial_models(100)["C"].eval()
        model.after_layer4.conv.weight.zero_()
        results, counts = read_fourth(model, torch.rand(1, 1, 128, 192),
                                      [(93, 192, 17, 0, 93, 192)], "C")
        self.assertEqual(counts[0, 2], 0)
        for key in ("X", "Y"):
            np.testing.assert_allclose(results["C"], results[key], atol=1e-14)
