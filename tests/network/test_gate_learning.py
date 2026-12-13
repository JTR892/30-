from copy import deepcopy
import unittest

import numpy as np
import torch

from weldstudy.gate_learning import clean_readouts, fixed_kernel_model, original_pair, train_fixed
from weldstudy.kernel_scale import read_fourth
from weldstudy.attention_budget import PreparedViews, trajectory
from weldstudy.train import ContrastiveSchedule


class GateLearningTests(unittest.TestCase):
    def test_fixed_sgd_matches_first_update_and_changes_later(self):
        data = tuple(torch.rand((16, 1, 128, 192), generator=torch.Generator().manual_seed(71)))
        learned = original_pair(11)[1]
        fixed = fixed_kernel_model(11)
        weight = learned.after_layer4.conv.weight.clone()
        stem = learned.backbone.conv1.weight.clone()
        projection = learned.projector[0].weight.clone()
        opt = torch.optim.SGD(learned.parameters(), lr=.005, momentum=.9)
        schedule = ContrastiveSchedule(data, PreparedViews((128, 192), .12, .5),
                                       batch_size=16, order_seed=31, augmentation_seed=41)
        updated, = trajectory(learned, schedule, opt, device="cpu", temperature=.20, stops=(1,))
        first = train_fixed(fixed, data, 31, 41, "cpu", steps=1)
        self.assertEqual(first.view_digest, updated.view_digest)
        self.assertEqual(first.losses, updated.losses)
        self.assertTrue(torch.equal(weight, fixed.after_layer4.conv.weight))
        self.assertFalse(torch.equal(weight, learned.after_layer4.conv.weight))
        self.assertFalse(torch.equal(stem, fixed.backbone.conv1.weight))
        self.assertFalse(torch.equal(projection, fixed.projector[0].weight))
        for k, v in fixed.state_dict().items():
            if not k.startswith("after_layer4."):
                torch.testing.assert_close(v, learned.state_dict()[k])

    def test_r_is_a_kernel_swap_and_b_is_unchanged(self):
        a, b = original_pair(91)
        r = deepcopy(b)
        kernel = b.after_layer4.conv.weight.detach().clone()
        with torch.no_grad():
            b.after_layer4.conv.weight.mul_(.15)
        x = torch.rand((2, 1, 128, 192), generator=torch.Generator().manual_seed(42))
        geo = [(240, 360, 0, 0, 128, 192), (160, 360, 21, 0, 85, 192)]
        for net in (a, b, r):
            net.eval()
        before = b.after_layer4.conv.weight.clone()
        values, maps = clean_readouts(b, x, geo, 'B', kernel)
        for key, net in [('B', b), ('R', r)]:
            prev = read_fourth(net, x, geo, 'B')[0]['B']
            np.testing.assert_array_equal(values[key], prev)
            self.assertEqual(maps[key].shape, (2, 4, 6))
        self.assertTrue(torch.equal(before, b.after_layer4.conv.weight))
        plain, weights = clean_readouts(a, x, geo, 'A')
        self.assertFalse(weights)
        np.testing.assert_array_equal(plain['A'], read_fourth(a, x, geo, 'A')[0]['A'])
        vec, maps = clean_readouts(r, x, geo, 'F')
        np.testing.assert_array_equal(vec['F'], values['R'])
