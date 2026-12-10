import unittest

import torch

from weldstudy.background_contrast import background_contrast_channels, resized_valid_mask


class BackgroundContrastTests(unittest.TestCase):
    def test_padding_creates_no_residual_on_constant_gray(self):
        mask = resized_valid_mask((7, 3), (9, 12)).unsqueeze(0)
        gray = 0.625 * mask
        out = background_contrast_channels(gray, mask, window=3)
        torch.testing.assert_close(out[:, :2], gray.expand(-1, 2, -1, -1))
        torch.testing.assert_close(out[:, 2:], torch.zeros_like(gray), atol=1e-6, rtol=0)

    def test_center_residual_keeps_both_gray_channels_and_signed_contrast(self):
        gray = torch.zeros((1, 1, 3, 3))
        gray[0, 0, 1, 1] = 0.125
        out = background_contrast_channels(gray, torch.ones_like(gray), window=3)
        torch.testing.assert_close(out[0, 2, 1, 1], torch.tensor(4 * (0.125 - 0.125 / 9)))
        self.assertLess(float(out[0, 2, 0, 0]), 0)
