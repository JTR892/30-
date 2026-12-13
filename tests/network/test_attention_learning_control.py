"""Feasibility of the proposed frozen gate, on synthetic tensors without SGD."""

from copy import deepcopy
import unittest

import torch

from weldstudy.contrastive import nt_xent
from weldstudy.models import paired_models


class AttentionLearningControlTests(unittest.TestCase):
    def test_freezing_gate_preserves_gradient_to_encoder(self):
        _, learned = paired_models(attention_at="layer4", hidden_dim=128, projection_dim=64,
                                   initialization_seed=17)
        fixed = deepcopy(learned)
        fixed.after_layer4.requires_grad_(False)
        self.assertEqual([k for k, p in fixed.named_parameters() if not p.requires_grad],
                         ["after_layer4.conv.weight"])
        images = torch.rand((4, 1, 128, 192), generator=torch.Generator().manual_seed(72))
        views = torch.cat((images, images.flip(-1)), dim=0).expand(-1, 3, -1, -1).contiguous()
        outputs = []
        for net in (learned, fixed):
            projected = net(views)
            outputs.append(projected.detach())
            nt_xent(*projected.chunk(2), temperature=.2).backward()
        torch.testing.assert_close(outputs[0], outputs[1])
        self.assertIsNone(fixed.after_layer4.conv.weight.grad)
        self.assertGreater(learned.after_layer4.conv.weight.grad.norm().item(), 0)
        baseline = dict(learned.named_parameters())
        for k, p in fixed.named_parameters():
            if p.requires_grad:
                torch.testing.assert_close(p.grad, baseline[k].grad)
        self.assertGreater(fixed.backbone.conv1.weight.grad.norm().item(), 0)

    def test_freezing_weights_is_different_from_detaching_the_map(self):
        _, net = paired_models(attention_at="layer4", hidden_dim=128, projection_dim=64,
                               initialization_seed=17)
        gate = net.after_layer4.requires_grad_(False)
        grid = torch.rand((2, 512, 4, 6), generator=torch.Generator().manual_seed(81),
                          requires_grad=True)
        weight = gate.attention_map(grid)
        self.assertFalse(torch.equal(weight[0], weight[1]))
        full, = torch.autograd.grad((grid * weight).sum(), grid)
        detached, = torch.autograd.grad((grid * weight.detach()).sum(), grid)
        self.assertGreater((full - detached).norm().item(), 0)
