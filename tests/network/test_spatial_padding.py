"""The optional spatial boundary keeps the original CBAM model contract."""

import unittest

import torch
from torch.nn import functional as F

from weldstudy.models import SpatialGate, gradient_descriptor, paired_models


class SpatialPaddingTest(unittest.TestCase):
    def test_explicit_reference_on_small_grid(self):
        features = torch.arange(24, dtype=torch.float32).reshape(1, 1, 4, 6)
        gate = SpatialGate(padding_mode="replicate")
        with torch.no_grad():
            gate.conv.weight.fill_(0.01)
        pooled = features.expand(-1, 2, -1, -1)
        expected = F.conv2d(F.pad(pooled, (3, 3, 3, 3), mode="replicate"),
                            gate.conv.weight).sigmoid()
        torch.testing.assert_close(gate.attention_map(features), expected)
        self.assertEqual(gate(features).shape, features.shape)

    def test_constant_input_distinguishes_boundary_rules(self):
        zeros = SpatialGate()
        replicate = SpatialGate(padding_mode="replicate")
        with torch.no_grad():
            zeros.conv.weight.fill_(0.01)
            replicate.load_state_dict(zeros.state_dict())
        features = torch.ones(1, 4, 4, 6)
        constant = replicate.attention_map(features)
        torch.testing.assert_close(constant, constant[0, 0, 0, 0].expand_as(constant))
        self.assertGreater(zeros.attention_map(features).std().item(), 0)

    def test_seeded_pair_changes_no_weights(self):
        arguments = dict(attention_at="layer4", hidden_dim=128, projection_dim=64,
                         initialization_seed=17)
        before_base, before_gate = paired_models(**arguments)
        after_base, after_gate = paired_models(**arguments, padding_mode="replicate")
        self.assertEqual(before_gate.after_layer4.conv.padding_mode, "zeros")
        self.assertEqual(after_gate.after_layer4.conv.padding_mode, "replicate")
        for a, b in ((before_base, after_base), (before_gate, after_gate)):
            self.assertEqual(a.state_dict().keys(), b.state_dict().keys())
            for name, param in a.state_dict().items():
                torch.testing.assert_close(param, b.state_dict()[name], rtol=0, atol=0)

    def test_centering_keeps_relative_spatial_response_and_unit_mean(self):
        gate = SpatialGate(mean_centered=True)
        original = SpatialGate()
        with torch.no_grad():
            gate.conv.weight.fill_(0.01)
            original.load_state_dict(gate.state_dict())
        image = torch.arange(24, dtype=torch.float32).reshape(1, 1, 4, 6) / 24
        features = torch.cat([image, image.flip(-1) + 0.5]).requires_grad_()
        weights = gate.attention_map(features)
        old = original.attention_map(features)
        torch.testing.assert_close(weights.mean((-2, -1)), torch.ones(2, 1))
        torch.testing.assert_close(weights - weights[..., :1, :1], old - old[..., :1, :1])
        gate(features).square().sum().backward()
        self.assertGreater(gate.conv.weight.grad.norm().item(), 0)
        self.assertTrue(torch.isfinite(features.grad).all().item())

    def test_centered_constant_response_is_identity(self):
        gate = SpatialGate(mean_centered=True)
        with torch.no_grad():
            gate.conv.weight.zero_()
        features = torch.arange(24, dtype=torch.float32).reshape(1, 1, 4, 6)
        torch.testing.assert_close(gate(features), features, rtol=0, atol=0)

    def test_contrast_gate_ignores_constant_offsets_in_its_input(self):
        gate = SpatialGate(mean_centered=True, local_contrast=True)
        grid = torch.arange(48, dtype=torch.float32).reshape(1, 2, 4, 6) / 48
        weights = gate.attention_map(grid)
        torch.testing.assert_close(weights, gate.attention_map(grid + 1))
        self.assertGreater(weights.std().item(), 0)
        torch.testing.assert_close(weights.mean(), torch.ones(()))

    def test_coherence_is_rotation_invariant_and_high_on_a_ramp(self):
        ramp = torch.arange(8, dtype=torch.float32).expand(8, 8)[None, None].clone()
        ramp.requires_grad_()
        coherence = gradient_descriptor(ramp, "coherence")
        rotated = gradient_descriptor(ramp.rot90(1, (-2, -1)), "coherence")
        torch.testing.assert_close(rotated, coherence.rot90(1, (-2, -1)))
        self.assertGreater(coherence[0, 0, 3, 3].item(), 0.95)
        torch.testing.assert_close(gradient_descriptor(torch.zeros_like(ramp), "energy"),
                                   torch.zeros_like(ramp))
        coherence.sum().backward()
        self.assertTrue(torch.isfinite(ramp.grad).all().item())
