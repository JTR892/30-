import unittest

import numpy as np

from weldstudy.detail_probe import fractions
from weldstudy.detail_statistics import (anchor_weights, joint_checks, local_vectors,
                                          location_draws, paired_component, ranking)
from weldstudy.region_retrieval import region_descriptor
from weldstudy.seed_statistics import paired_draws


class DetailStatisticsTests(unittest.TestCase):
    def test_varied_frame_and_orientation(self):
        rng = np.random.default_rng(33)
        fields = [(329, 607, 12, 0, 104, 192), (650, 701, 0, 27, 128, 138)]
        rect = [(22, 48, 444, 110), (130, 6, 365, 533)]
        normalized = np.array(rect)/np.array(fields)[:, [1, 0, 1, 0]]
        for pitch in (8, 16, 32):
            shape = (2, 5, 128//pitch, 192//pitch)
            grid = rng.uniform(size=shape).astype('f')
            gates = rng.uniform(size=(2, *shape[2:])).astype('f')
            plain = np.eye(2, 5)
            for gate in (None, gates):
                actual, zero = local_vectors(grid, fields, normalized, plain, gate)
                self.assertFalse(zero.any())
                for i in range(2):
                    g = grid[i].astype(float)
                    if gate is not None:
                        g *= gate[i]
                    expected = region_descriptor(g.transpose(1, 2, 0), rect[i], fields[i], pitch)
                    np.testing.assert_allclose(actual[i], expected, rtol=0, atol=3e-14)
            unit, zero = local_vectors(grid*0, fields, normalized, plain, gates)
            np.testing.assert_array_equal(unit, plain)
            self.assertTrue(zero.all())

    def test_class_group_and_ties(self):
        a = np.array([0, 0, 0, 1, 1, 2, 3, 4, 5, 6, 7])
        g = np.array([0, 0, 1, 0, 3, 2, 2, 7, 8, 8, 8])
        labels = np.repeat(np.arange(8), 7)
        pos, neg = anchor_weights(labels, a, g)
        np.testing.assert_allclose(pos[0, :3], [.25, .25, .5])
        np.testing.assert_allclose(neg[0, 3:6], [1/14, 1/14, 1/7])
        for w in (pos, neg):
            np.testing.assert_allclose(w.sum(1), 1., rtol=0, atol=1e-14)
        d = np.random.default_rng(84).integers(0, 8, (len(labels), len(a))).astype(float)
        d[0] = 3
        d[1] = np.arange(len(a))
        d[2] = np.arange(len(a))[::-1]
        scores = ranking(d, pos, neg)
        for i, y in enumerate(d):
            pair = y[None, :]-y[:, None]
            ref = ((pair > 0) + .5*(pair == 0)) * pos[i, :, None] * neg[i, None, :]
            np.testing.assert_allclose(scores[i], [pos[i] @ y, neg[i] @ y, ref.sum()], atol=1e-14)
        np.testing.assert_allclose(scores[:3, 2], [.5, 1., 0.], atol=1e-14)
        with self.assertRaises(ValueError):
            anchor_weights(labels, a[:-1], g[:-1])

    def test_target_and_all_its_copies_are_removed(self):
        boxes = np.array([[0., .5, .3, .6], [.111, 0., .35, .065], [.5, .1, 1., .9]])
        responses = np.random.default_rng(735).normal(size=(3, 384))
        counts = np.array([[1, 1, 1], [2, 0, 1], [1, 0, 3], [3, 0, 0], [0, 3, 0]])
        keep = np.array([True, False, True])
        calc = location_draws(responses, boxes, counts, keep)
        m = fractions(boxes)
        for j, c in enumerate(counts[:3]):
            sample = np.repeat(np.arange(3), c)
            out = []
            for i in sample:
                if keep[i]:
                    mean = responses[sample[sample != i]].mean(0)
                    out.append((m[i]-m[i, ::-1]) @ (responses[i]-mean))
            self.assertAlmostEqual(np.mean(out), calc[j], places=12)
        self.assertTrue(np.isnan(calc[3:]).all())

    def test_all_components_required(self):
        draws = paired_draws()
        w = np.r_[np.ones(31), 1e-13]
        component = paired_component(w, draws, np.ones(2000))
        self.assertEqual((component['wins'], component['ties']), (31, 1))
        families = {
            key: [dict(**component, scope=scope, complete=True)
                  for scope in ('threefold', 'expanded') for _ in range(n)]
            for key, n in [('fine', 2), ('B2', 4), ('B3', 4)]
        }
        families['fine'][0]['group_lo'] = -.1
        families['B3'][1]['missing'] = 1
        results = joint_checks(families)
        self.assertEqual([results[k]['passed'] for k in ('fine', 'B2', 'B3')], [False, True, False])
        self.assertEqual(results['B2']['p_holm'], 3*component['p_win'])
        families['B2'].pop()
        self.assertFalse(joint_checks(families)['B2']['passed'])
