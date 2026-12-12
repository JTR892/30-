import unittest

import torch
from torch import nn
from copy import deepcopy

from weldstudy.attention_budget import PreparedViews, fixed_losses, per_image_loss, trajectory
from weldstudy.contrastive import nt_xent
from weldstudy.train import ContrastiveSchedule, train_encoder


class BudgetTest(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(13)
            self.data = torch.rand(7, 1, 4, 6)
            self.model = nn.Sequential(nn.Flatten(), nn.Linear(72, 8), nn.BatchNorm1d(8))
        self.device = torch.device("cpu")

    def schedule(self):
        return ContrastiveSchedule(self.data, PreparedViews((4, 6), .12, .5),
                                   batch_size=4, order_seed=101, augmentation_seed=102)

    def test_reading_milestone_preserves_optimizer_and_random_stream(self):
        direct = deepcopy(self.model)
        a, b = [torch.optim.SGD(x.parameters(), .005, momentum=.9) for x in (self.model, direct)]
        run = trajectory(self.model, self.schedule(), a, temperature=.2, device=self.device,
                         stops=(2, 8))
        first = next(run)
        saved = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        last = next(run)
        self.assertEqual(first.exposure_histogram, {1: 6, 2: 1})
        self.assertEqual(last.exposure_histogram, {4: 3, 5: 4})
        self.assertEqual(first.losses, last.losses[:2])
        self.assertFalse(torch.equal(saved["1.weight"], self.model[1].weight))
        expected = train_encoder(direct, self.schedule().batches(8), b, temperature=.2,
                                 device=self.device)
        self.assertEqual(last.losses, expected.losses)
        for k, v in self.model.state_dict().items():
            torch.testing.assert_close(v, direct.state_dict()[k], atol=0, rtol=0)

    def test_loss_matches_full_batch(self):
        x, y = self.data[:4].flatten(1), self.data[3:].flatten(1)
        torch.testing.assert_close(per_image_loss(x, y, .2).mean(), nt_xent(x, y, .2))

    def test_fixed_losses_preserve_bn_and_exclude_padded_anchors(self):
        saved = deepcopy(self.model.state_dict())
        loss = fixed_losses(self.model, self.data, device=self.device, batch_size=4)
        self.assertEqual(loss.shape, (2, 7))
        self.assertTrue((loss == fixed_losses(self.model, self.data, device=self.device,
                                              batch_size=4)).all())
        for k, v in self.model.state_dict().items():
            torch.testing.assert_close(v, saved[k], rtol=0, atol=0)
        schedule = ContrastiveSchedule(self.data, PreparedViews((4, 6), .12, .5),
                                       batch_size=4, order_seed=6101, augmentation_seed=6102)
        for start, batch in enumerate(schedule.batches(2)):
            with torch.no_grad():
                x, y = self.model(torch.cat((batch.view_one, batch.view_two))).chunk(2)
                v = per_image_loss(x, y, .2)
            for pos, i in enumerate(batch.indices[:4-start]):
                self.assertEqual(loss[0, i], v[pos].item())
