import math
import unittest

import numpy as np
import torch
from torch import nn

from weldstudy.augment import RadiographViews, uint16_to_unit
from weldstudy.contrastive import nt_xent
from weldstudy.features import fit_scoped_centers
from weldstudy.models import SpatialGate, paired_models
from weldstudy.train import contrastive_batches


class InputTests(unittest.TestCase):
    def test_16bit_values_survive_letterboxing(self):
        image = np.array([[0, 1000, 1001, 65535], [0, 0, 32000, 0]], dtype=np.uint16)
        expected = torch.tensor(image.astype(np.float64) / 65535, dtype=torch.float32)
        torch.testing.assert_close(uint16_to_unit(image)[0], expected, rtol=0, atol=1e-7)
        views = RadiographViews((4, 4), brightness_jitter=0, flip_probability=0)
        canvas = views.evaluation(image)
        self.assertEqual(canvas.shape, (3, 4, 4))
        torch.testing.assert_close(canvas[:, 1:3, :], expected.expand(3, -1, -1), rtol=0, atol=1e-7)
        self.assertEqual(float(canvas[:, [0, 3], :].abs().sum()), 0)
        self.assertGreater(float(canvas[0, 1, 2]), float(canvas[0, 1, 1]))
        tall = views.evaluation(image.T)
        torch.testing.assert_close(tall, canvas.transpose(1, 2), rtol=0, atol=1e-7)

    def test_paired_stream_covers_nonmultiple_tail(self):
        images = [np.full((4, 4), 2000 * (i + 1), dtype=np.uint16) for i in range(7)]
        transform = RadiographViews((4, 4), brightness_jitter=0.01, flip_probability=0.5)
        settings = dict(batch_size=3, steps=3, order_seed=12, augmentation_seed=34)
        batches = list(contrastive_batches(images, transform, **settings))
        replay = list(contrastive_batches(images, transform, **settings))
        self.assertEqual({i for batch in batches for i in batch.indices}, set(range(7)))
        any_different = False
        for batch, repeated in zip(batches, replay):
            self.assertEqual(len(set(batch.indices)), 3)
            self.assertEqual(batch.indices, repeated.indices)
            for views, repeated_views in (
                (batch.view_one, repeated.view_one), (batch.view_two, repeated.view_two),
            ):
                torch.testing.assert_close(views, repeated_views, rtol=0, atol=0)
                for index, view in zip(batch.indices, views):
                    expected = 2000 * (index + 1) / 65535
                    self.assertLess(abs(view[0, 0, 0].item() - expected), 0.010001 * expected)
            any_different |= not torch.equal(batch.view_one, batch.view_two)
        self.assertTrue(any_different)


class LossTests(unittest.TestCase):
    def test_orthogonal_views_have_analytic_loss(self):
        embeddings = torch.eye(2, dtype=torch.float64)
        expected = math.log1p(2 / math.e)
        self.assertAlmostEqual(nt_xent(embeddings, embeddings, 1).item(), expected, places=12)

    def test_asymmetric_views_match_scalar_definition_and_finite_differences(self):
        one = torch.tensor([[1., .2, .3], [.4, .9, .2], [-.1, .3, .8]], dtype=torch.float64, requires_grad=True)
        two = torch.tensor([[.7, .6, .1], [.2, .8, -.2], [-.3, .2, .5]], dtype=torch.float64, requires_grad=True)
        temperature = 0.4
        raw = [tuple(v) for pair in zip(one.tolist(), two.tolist()) for v in pair]
        unit = [tuple(c / math.hypot(*v) for c in v) for v in raw]
        individual = []
        for i, x in enumerate(unit):
            weights = [
                math.exp(sum(a * b for a, b in zip(x, y)) / temperature) if i != j else 0
                for j, y in enumerate(unit)
            ]
            individual.append(-math.log(weights[i ^ 1] / sum(weights)))
        observed = nt_xent(one, two, temperature)
        self.assertAlmostEqual(observed.item(), sum(individual) / len(individual), places=12)
        self.assertGreater(nt_xent(one, two.roll(1, 0), temperature).item(), observed.item())
        self.assertTrue(torch.autograd.gradcheck(lambda x, y: nt_xent(x, y, temperature), (one, two)))


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(4)

    def test_spatial_gate_with_known_channel_reductions(self):
        gate = SpatialGate().double()
        with torch.no_grad():
            gate.conv.weight.zero_()
            gate.conv.weight[0, 0, 3, 3] = .5
            gate.conv.weight[0, 1, 3, 3] = -1
            gate.conv.weight[0, 1, 3, 4] = .25
        features = torch.tensor([[[[-1., 2., 4.]], [[3., 0., -4.]]]], dtype=torch.float64)
        logits = [-2., -.5, -4.]
        expected = torch.tensor([1 / (1 + math.exp(-x)) for x in logits], dtype=torch.float64)
        torch.testing.assert_close(gate(features), features * expected, rtol=1e-12, atol=1e-12)

    def test_paired_state_and_attachment_points(self):
        images = torch.zeros(2, 3, 64, 96)
        for stage, spatial_shape in (("layer3", (2, 1, 4, 6)), ("layer4", (2, 1, 2, 3))):
            with self.subTest(stage=stage):
                rng = torch.random.get_rng_state()
                baseline, spatial = paired_models(
                    attention_at=stage, hidden_dim=32, projection_dim=16, initialization_seed=17,
                )
                torch.testing.assert_close(rng, torch.random.get_rng_state(), rtol=0, atol=0)
                initial = baseline.state_dict()
                paired = spatial.state_dict()
                self.assertEqual(set(paired) - set(initial), {f"after_{stage}.conv.weight"})
                self.assertEqual(paired[f"after_{stage}.conv.weight"].numel(), 98)
                for key in initial:
                    torch.testing.assert_close(initial[key], paired[key], rtol=0, atol=0)
                    self.assertNotEqual(initial[key].data_ptr(), paired[key].data_ptr())
                gate = getattr(spatial, f"after_{stage}")
                shapes = []
                hook = gate.conv.register_forward_hook(lambda mod, inputs, output: shapes.append(output.shape))
                baseline.eval()
                spatial.eval()
                with torch.inference_mode():
                    pooled = baseline.encode(images)
                    torch.testing.assert_close(pooled, baseline.backbone(images), rtol=0, atol=0)
                    self.assertEqual(pooled.shape, (2, 512))
                    self.assertEqual(spatial(images).shape, (2, 16))
                hook.remove()
                self.assertEqual(shapes, [spatial_shape])
                other = "layer4" if stage == "layer3" else "layer3"
                self.assertIsInstance(getattr(spatial, f"after_{other}"), nn.Identity)


class ClusteringTests(unittest.TestCase):
    def test_identical_training_and_common_scope_share_the_fit(self):
        features = np.eye(9, dtype=np.float32)
        fits = fit_scoped_centers(features, common_count=len(features))
        self.assertIs(fits["Sr"], fits["S25"])
        self.assertEqual(len(set(fits["S25"].predict(features))), len(features))
