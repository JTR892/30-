import unittest

import torch
from torch.nn import functional as F

from weldstudy.local_consistency import layer3_valid_mask, local_alignment_loss


class LocalConsistencyTest(unittest.TestCase):
    def test_nominal_centers_follow_the_flipped_canvas(self):
        for height, width in [(71, 39), (128, 61), (128, 63), (32, 182), (128, 192)]:
            scale = min(128 / height, 192 / width)
            h, w = max(1, round(height * scale)), max(1, round(width * scale))
            y, x = (128 - h) // 2, (192 - w) // 2
            pixels = torch.zeros(128, 192, dtype=torch.bool)
            pixels[y:y+h, x:x+w] = True
            for flip in (False, True):
                view = pixels.flip([-1]) if flip else pixels
                grid = view[8::16, 8::16]
                expected = grid.flip([-1]) if flip else grid
                actual = layer3_valid_mask((height, width), (128, 192), flipped=flip)
                self.assertTrue(torch.equal(actual, expected))

    def test_equal_image_weight_and_backpropagation(self):
        rng = torch.Generator().manual_seed(37)
        first, second = torch.randn(2, 2, 5, 2, 3, generator=rng)
        first.requires_grad_()
        second.requires_grad_()
        features = torch.cat((first[0:1], first[1:2].flip([-1]), second.flip([-1])))
        flips = torch.tensor([False, True, True, True])
        mask = torch.tensor([[[1, 0, 0], [0, 0, 0]], [[1, 1, 1], [1, 1, 0]]], dtype=torch.bool)
        loss = local_alignment_loss(features, flips, mask)
        expected = torch.stack([
            (1 - F.cosine_similarity(a[:, m], b[:, m], dim=0)).mean()
            for a, b, m in zip(first, second, mask)
        ]).mean()
        torch.testing.assert_close(loss, expected)
        loss.backward()
        for grad in (first.grad, second.grad):
            self.assertGreater(grad.norm().item(), 0)
            self.assertEqual(grad[0, :, 1].abs().sum().item(), 0)
