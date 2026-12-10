import unittest

import torch
from torch import nn

from weldstudy.contrastive import nt_xent
from weldstudy.models import LocalBottleneck, attach_local_bottleneck, paired_models


class LocalBottleneckTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(4)

    def test_two_fusion_rules_keep_the_same_residual(self):
        values = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]])
        for combine, expected in (
            ("multiply", values + 0.1 * values.square()),
            ("add", values + 0.1 * values),
        ):
            with self.subTest(combine=combine):
                block = LocalBottleneck(1, 1, combine)
                block.left = nn.Identity()
                block.right = nn.Identity()
                block.expand = nn.Identity()
                torch.testing.assert_close(block(values), expected)

    def test_shared_initialization_and_simclr_gradient(self):
        settings = dict(attention_at="layer4", hidden_dim=32, projection_dim=16, initialization_seed=17)
        _, control = paired_models(**settings)
        initial = control.state_dict()
        models = {}
        for combine in ("multiply", "add"):
            _, model = paired_models(**settings)
            rng = torch.random.get_rng_state()
            self.assertIs(attach_local_bottleneck(model, combine=combine, initialization_seed=17), model)
            torch.testing.assert_close(rng, torch.random.get_rng_state(), rtol=0, atol=0)
            self.assertEqual(sum(p.numel() for p in model.after_layer3.parameters()), 25_792)
            for key, value in initial.items():
                torch.testing.assert_close(value, model.state_dict()[key], rtol=0, atol=0)
            models[combine] = model

        for key, value in models["multiply"].after_layer3.state_dict().items():
            torch.testing.assert_close(value, models["add"].after_layer3.state_dict()[key], rtol=0, atol=0)

        generator = torch.Generator().manual_seed(42)
        images = torch.rand((4, 3, 64, 96), generator=generator)
        for combine, model in models.items():
            with self.subTest(combine=combine):
                outputs = model(images)
                self.assertEqual(outputs.shape, (4, 16))
                loss = nt_xent(outputs[:2], outputs[2:], temperature=0.2)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                for branch in (model.after_layer3.left, model.after_layer3.right, model.after_layer3.expand):
                    self.assertTrue(torch.isfinite(branch[0].weight.grad).all())
                    self.assertGreater(branch[0].weight.grad.abs().sum().item(), 0.0)
