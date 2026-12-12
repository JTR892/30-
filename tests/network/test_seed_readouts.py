import unittest

import numpy as np
import torch

from weldstudy.models import paired_models
from weldstudy.seed_readouts import ARMS, CHECKPOINTS, FOURTH, read_batch
from weldstudy.spatial_controls import field_areas


class ReadoutTests(unittest.TestCase):
    @torch.inference_mode()
    def test_all_registered_views_and_weight_interventions(self):
        models = paired_models(attention_at="layer4", hidden_dim=128,
                               projection_dim=64, initialization_seed=76)
        data = torch.rand((2, 1, 256, 384), generator=torch.Generator().manual_seed(19))
        full = (256, 384, 0, 0, 256, 384)
        narrow = (190, 270, 7, 20, 242, 344)
        geo = (full, narrow)
        area = np.zeros((2, 3, 16, 24), dtype=np.int64)
        area[:, 0] = np.stack([field_areas((16, 24), g[2:], 16) for g in geo])
        area[:, 1, 3, 4] = 1
        area[:, 2, 12, 19] = 1
        all_views = {}
        for recipe, model_name, step, prefix in CHECKPOINTS:
            model = models[int(model_name == "Z")].eval()
            samples = []
            handle = model.backbone.layer3.register_forward_hook(lambda m, a, y: samples.append(y))
            maps = []
            capture = model.backbone.layer4.register_forward_hook(lambda m, a, y: maps.append(y))
            views, zero, motion = read_batch(model, data, geo, area, prefix)
            handle.remove()
            capture.remove()
            self.assertFalse(zero.any())
            self.assertFalse(set(views) & set(all_views))
            self.assertEqual(len(maps), int(recipe == "O" and step == 128))
            for arm, v in views.items():
                self.assertEqual(v.shape, (2, 512 if arm in FOURTH else 256))
                np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1, atol=1e-12)
            raw = samples[0][:, :, 3, 4].double().numpy()
            raw /= np.linalg.norm(raw, axis=1, keepdims=True)
            np.testing.assert_allclose(views[prefix + "R"], raw, atol=1e-12)
            if prefix == "Z128":
                self.assertTrue(np.all(motion[:, 2] > 0))
                self.assertTrue(np.all(motion[:, 2] <= motion[:, 1]))
                for name, grid in (("Z4", model.after_layer4(maps[0])), ("C4", maps[0])):
                    x = grid[0].double().mean((1, 2))
                    np.testing.assert_allclose(views[name][0], (x / x.norm()).numpy(), atol=2e-8)
                self.assertFalse(np.allclose(views["Z4"], views["S4"]))
            all_views.update(views)
        self.assertEqual(len(ARMS), 16)
        self.assertEqual(set(all_views), set(ARMS))
        # Both synthetic models still have the exact same untrained backbone.
        np.testing.assert_allclose(all_views["C4"], all_views["N4"], atol=1e-12)
