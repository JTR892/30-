import unittest

import numpy as np
import torch

from weldstudy.detail_encoder import DEPTH, descriptors, intervention_vectors, native
from weldstudy.gate_learning import original_pair, fixed_kernel_model, clean_readouts
from weldstudy.spatial_centers import assign_queries, fit_anchors


class DepthTests(unittest.TestCase):
    def test_clean_and_probe_match_all_arms(self):
        images = torch.rand((3, 1, 128, 192), generator=torch.Generator().manual_seed(15))
        geo = [(167, 384, 22, 0, 84, 192)]*3
        seen = set()
        for model, arm in zip((*original_pair(11), fixed_kernel_model(11)), "ABF"):
            model.eval()
            init = model.after_layer4.conv.weight.detach().clone() if arm == "B" else None
            if arm == "B":
                with torch.no_grad():
                    model.after_layer4.conv.weight.mul_(.4)
            grid, weights = native(model, images, arm, init)
            old, _ = clean_readouts(model, images, geo, arm, init)
            clean = descriptors(grid, weights, geo, arm)
            probe = intervention_vectors(grid, weights, geo[0][2:], arm)
            for key, y in old.items():
                np.testing.assert_array_equal(y, clean[key+"4"])
            for name, x in clean.items():
                seen.add(name)
                self.assertEqual(x.shape, (3, 2**(int(name[1])+5)))
                np.testing.assert_allclose(x, probe[name], rtol=0, atol=1e-12)
        self.assertEqual(seen, set(DEPTH))

    def test_matched_center_fit_widths(self):
        rng = np.random.default_rng(12)
        for d in (128, 256, 512):
            x = rng.normal(size=(88, d))
            x /= np.linalg.norm(x, axis=1)[:, None]
            c, y = fit_anchors(x[:80])
            q, k = assign_queries(x[80:], c, x[:80], np.arange(80)//2, line="B")
            np.testing.assert_array_equal(np.r_[y, q], np.linalg.norm(x[:, None]-c, axis=-1).argmin(1))
            self.assertTrue(all(len(set(row//2)) == 5 for row in k))
