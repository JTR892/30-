"""Offline checks for RC-DEV-PRE using generated images and random weights."""

import unittest

import numpy as np
import torch
from torchvision.models import resnet18
from torchvision.transforms.functional import normalize

from weldstudy.augment import RadiographViews
from weldstudy.frozen_reference import ARMS, SHAPE, extract, fields, frozen_stage3, input_batch


class FrozenReferenceTests(unittest.TestCase):
    def test_padding_and_numeric_scale(self):
        pixels = np.full((31, 31), 65535, dtype=np.uint16)
        gray = RadiographViews(SHAPE, 0., 0.).prepare(pixels)[None]
        before = gray.clone()
        raw = input_batch(gray, standardized=False)
        primary = input_batch(gray, standardized=True)
        self.assertEqual(tuple(primary.shape), (1, 3, 256, 384))
        torch.testing.assert_close(raw, before.repeat(1, 3, 1, 1))
        torch.testing.assert_close(primary, normalize(raw, [0.485, 0.456, 0.406],
                                                     [0.229, 0.224, 0.225]))
        torch.testing.assert_close(gray, before)
        self.assertTrue(torch.all(raw[:, :, :, :64] == 0))
        self.assertTrue(torch.all(primary[:, :, :, :64] < 0))

    def test_single_model_two_scales_matching_fields(self):
        # Use a smaller 4×6 feature grid with a partial last batch.
        rng = np.random.default_rng(924)
        x = torch.from_numpy(rng.random((3, 1, 64, 96), dtype=np.float32))
        x[0].fill_(0.25)
        masks, stats = fields(x, [(0, 0, 64, 96)] * 3)
        np.testing.assert_array_equal(masks[:, 1].sum((1, 2)), masks[:, 2].sum((1, 2)))
        self.assertTrue(stats[0, 3])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(415)
            model = resnet18(weights=None).eval()
            stage = frozen_stage3(model.state_dict())
        self.assertFalse(any(p.requires_grad for p in stage.parameters()))
        self.assertFalse(any(m.training for m in stage.modules()))
        before = {k: v.clone() for k, v in stage.named_buffers()}
        block, flags = extract(stage, x, masks, device="cpu", batch_size=2)
        self.assertEqual(block.shape, (3, len(ARMS), 256))
        self.assertEqual(flags.shape, (3, 2, 2))
        np.testing.assert_allclose(np.linalg.norm(block, axis=2), 1, rtol=1e-12)
        with torch.inference_mode():
            for i, normalized in enumerate((True, False)):
                rgb = x.repeat(1, 3, 1, 1)
                if normalized:
                    rgb = normalize(rgb, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
                a = model.maxpool(model.relu(model.bn1(model.conv1(rgb))))
                grid = model.layer3(model.layer2(model.layer1(a))).numpy()
                for j in range(3):
                    for k in range(3):
                        ref = np.average(grid[j], axis=(1, 2), weights=masks[j, k])
                        np.testing.assert_allclose(block[j, 3*i+k], ref / np.linalg.norm(ref),
                                                   atol=2e-6, rtol=0)
        for k, v in stage.named_buffers():
            torch.testing.assert_close(v, before[k], atol=0, rtol=0)

    def test_missing_classifier_rejected_before_truncation(self):
        state = resnet18(weights=None).state_dict()
        del state["fc.weight"]
        with self.assertRaisesRegex(RuntimeError, "fc.weight"):
            frozen_stage3(state)
