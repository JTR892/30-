import unittest

import torch
from torch.nn import functional as F

from weldstudy.contrastive import nt_xent
from weldstudy.decoupled import per_anchor, train_decoupled
from weldstudy.gate_learning import original_pair


class DecoupledTests(unittest.TestCase):
    def test_values_and_gradients(self):
        gen = torch.Generator().manual_seed(99)
        for n in (2, 5, 16):
            a, b = [torch.randn(n, 7, dtype=torch.float64, generator=gen, requires_grad=True)
                    for _ in range(2)]
            z = F.normalize(torch.cat([a, b]))
            sims = z @ z.T / .2
            reference = []
            for i in range(2*n):
                partner = (i+n) % (2*n)
                neg = [j for j in range(2*n) if j not in (i, partner)]
                reference.append((sims[i, neg]-sims[i, partner]).exp().sum().log())
            target = torch.stack(reference)
            output = per_anchor(a, b)
            torch.testing.assert_close(target, output)
            torch.testing.assert_close(F.softplus(output).mean(), nt_xent(a, b, .2))
            actual = torch.autograd.grad(output.mean(), (a, b))
            expected = torch.autograd.grad(target.mean(), (a, b))
            for x, y in zip(actual, expected):
                torch.testing.assert_close(x, y)

    def test_negative_value_and_no_diagonal(self):
        x = torch.eye(2)
        self.assertTrue((per_anchor(x, x) < 0).all())
        y = torch.ones(16, 2)
        torch.testing.assert_close(per_anchor(y, y), torch.full((32,), 30.).log())

    def test_paired_steps(self):
        torch.set_num_threads(2)
        g = torch.Generator().manual_seed(3)
        images = tuple(torch.rand(1, 64, 96, generator=g) for _ in range(16))
        for device in (["cpu", "mps"] if torch.backends.mps.is_available() else ["cpu"]):
            signatures = []
            for i, net in enumerate(original_pair(92)):
                p = net.after_layer4.conv.weight if i else net.backbone.conv1.weight
                start = p.detach().clone()
                trace = train_decoupled(net, images, 31, 43, device, steps=2)
                self.assertEqual(trace.exposure_histogram, {2: 16})
                self.assertTrue(torch.isfinite(torch.tensor(trace.losses)).all())
                signatures.append(trace.view_digest)
                finish = net.after_layer4.conv.weight if i else net.backbone.conv1.weight
                self.assertFalse(torch.equal(start, finish.cpu()))
            self.assertEqual(*signatures)
