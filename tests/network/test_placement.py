import unittest

import numpy as np
import torch

from weldstudy.detail_encoder import native, descriptors
from weldstudy.gate_learning import original_pair, train_fixed
from weldstudy.placement import (
    StageTwoModel, train_stage_two, baseline_readouts, equal_fusion,
    stage_two_controls, stage_two_readouts,
)
from weldstudy.placement_evaluation import READOUTS, width
from weldstudy.spatial_centers import fit_anchors, assign_queries
from weldstudy.spatial_controls import field_areas


def frames(count):
    return torch.rand((count, 1, 128, 192), generator=torch.Generator().manual_seed(883))


class PlacementTests(unittest.TestCase):
    def test_shared_start_batches_and_gradients(self):
        a, b = original_pair(19)
        c = StageTwoModel(19)
        for name, x in c.state_dict().items():
            self.assertTrue(torch.equal(x, b.state_dict()[name.replace("after_layer2", "after_layer4")]))
            if not name.startswith("after_"):
                self.assertTrue(torch.equal(x, a.state_dict()[name]))
        data = tuple(frames(19))
        device = torch.device("cpu")
        old = train_fixed(a, data, 29, 41, device, steps=2)
        new = train_stage_two(c, data, 29, 41, device, steps=2)
        self.assertEqual(new.view_digest, old.view_digest)
        self.assertEqual(new.exposure_histogram, {2: 13, 1: 6})
        self.assertEqual(c.after_layer2.conv.weight.numel(), 98)
        gate = c.after_layer2.conv.weight
        self.assertTrue(torch.isfinite(gate.grad).all())
        self.assertGreater(gate.grad.abs().sum().item(), 0.)
        self.assertFalse(torch.equal(gate, b.after_layer4.conv.weight))
        self.assertFalse(torch.equal(c.backbone.conv1.weight, b.backbone.conv1.weight))

    def test_eleven_readouts_and_training_path(self):
        x = frames(3)
        fields = [(128, 192, 0, 0, 128, 192)] * 3
        a, b = original_pair(7)
        c = StageTwoModel(7)
        with self.assertRaises(ValueError):
            stage_two_readouts(c, x, fields)
        with self.assertRaises(ValueError):
            baseline_readouts(a, x, fields, gated=False)
        vectors, old = {}, {}
        for net, arm in zip((a, b), "AB"):
            net.eval()
            views, _ = baseline_readouts(net, x, fields, gated=(arm == "B"))
            vectors.update(views)
            initial = net.after_layer4.conv.weight if arm == "B" else None
            grids, gates = native(net, x, arm, initial)
            old.update(descriptors(grids, gates, fields, arm))
            np.testing.assert_array_equal(views[arm], old[arm+"4"])
        np.testing.assert_allclose(vectors["B0"], old["B4p"], rtol=0, atol=1e-14)
        for arm, orig in (("E", "A"), ("D", "B"), ("D0", "B"), ("Ds", "B")):
            v = np.sqrt(2) * vectors[arm]
            np.testing.assert_allclose(v[:, :128], old[orig+"2"], rtol=0, atol=1e-14)
            np.testing.assert_allclose(v[:, 128:], vectors[orig+arm[1:]], rtol=0, atol=1e-14)
        c.eval()
        views, _ = stage_two_readouts(c, x, fields)
        vectors.update(views)
        with torch.no_grad():
            y = c.encode(x.expand(-1, 3, -1, -1)).double()
            expected = torch.nn.functional.normalize(y).numpy()
        np.testing.assert_allclose(views["C"], expected, rtol=0, atol=1e-7)
        self.assertEqual(set(vectors), set(READOUTS))
        self.assertEqual(len(vectors), 11)
        for name, rows in vectors.items():
            self.assertEqual(rows.shape, (3, width(name)))
            np.testing.assert_allclose(np.linalg.norm(rows, axis=1), 1., rtol=0, atol=1e-13)
        for mark in ("C0", "Cs"):
            self.assertGreater(np.linalg.norm(vectors["C"]-vectors[mark]), .001)

    def test_control_conserves_weight_and_padding(self):
        fields = [(43, 192, 42, 0, 43, 192), (128, 9, 0, 91, 128, 9)]
        raw = np.arange(768, dtype=np.float32).reshape(2, 16, 24) / 768
        const, shifted, counts = stage_two_controls(raw, fields)
        for i, geo in enumerate(fields):
            a = field_areas((16, 24), geo[2:], 8)
            m = shifted[i, 0]
            self.assertAlmostEqual(float(np.average(raw[i], weights=a)), float(const[i, 0, 0, 0]), 6)
            np.testing.assert_array_equal(m[a == 0], raw[i][a == 0])
            for val in np.unique(a[a > 0]):
                vals = raw[i][a == val]
                np.testing.assert_array_equal(m[a == val], np.roll(vals, len(vals)//2))
            self.assertEqual(counts[i, 2], np.count_nonzero(m != raw[i]))
            self.assertEqual(counts[i, 0], np.count_nonzero(a))

    def test_fusion_and_center_geometry(self):
        rng = np.random.default_rng(19)
        def rows(dim):
            z = rng.normal(size=(92, dim))
            return z/np.linalg.norm(z, axis=1, keepdims=True)
        a, b = rows(128), rows(512)
        joined = equal_fusion(a, b)
        np.testing.assert_allclose(joined @ joined.T, (a@a.T + b@b.T)/2, atol=1e-14, rtol=0)
        c, y = fit_anchors(joined[:80])
        p, near = assign_queries(joined[80:], c, joined[:80], np.arange(80)//2, line="B")
        np.testing.assert_array_equal(np.r_[y, p], np.linalg.norm(joined[:, None]-c, axis=-1).argmin(1))
        self.assertTrue(all(len(set(z//2)) == 5 for z in near))
