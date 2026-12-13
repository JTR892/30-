import unittest

import numpy as np
import torch

from weldstudy.gate_learning import clean_readouts, original_pair
from weldstudy.gate_probe import attenuations
from weldstudy.gate_response import probe_batch, responses


class LocalResponseTests(unittest.TestCase):
    def test_all_tiles_match_single_image_readout(self):
        inputs = np.random.default_rng(17).random((2, 128, 192), dtype=np.float32)
        fields = [(160, 360, 21, 0, 85, 192), (600, 600, 0, 32, 128, 128)]
        variants = np.stack([attenuations(x, b[2:])[0] for x, b in zip(inputs, fields)])
        b = original_pair(82)[1].eval()
        initial = b.after_layer4.conv.weight.detach().clone()
        with torch.no_grad():
            b.after_layer4.conv.weight.add_(.03)
        packet = probe_batch(b, 'B', initial, inputs, variants, fields, 'cpu')
        x = np.concatenate((inputs[:, None], variants), axis=1).reshape(50, 1, 128, 192)
        geo = [f for f in fields for _ in range(25)]
        expected, _ = clean_readouts(b, torch.from_numpy(x), geo, 'B', initial)
        for tag in 'BR':
            np.testing.assert_allclose(packet[tag].reshape(50, 512), expected[tag], atol=1e-13)

    def test_signed_cluster_id_changes(self):
        vectors = np.array([[[1., 0.], [1., 0.], [0., 1.], [-1., 0.]]])
        centers = np.array([[.9, 0.], [0., .2], [-.8, 0.]])
        angle, prediction, gap = responses(vectors, centers)
        np.testing.assert_allclose(angle, [[0., 90., 180.]])
        np.testing.assert_array_equal(prediction, [[0, 0, 1, 2]])
        reference = np.linalg.norm(vectors[:, :, None, :] - centers, axis=3)
        np.testing.assert_allclose(gap, np.diff(np.sort(reference)[:, :, :2], axis=2)[:, :, 0])
