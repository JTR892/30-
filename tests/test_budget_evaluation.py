import unittest

import numpy as np

from weldstudy.budget_evaluation import ARMS, evaluate_criteria, summarize


class BudgetEvaluationTests(unittest.TestCase):
    def test_difference_in_differences_and_coverage(self):
        series = {k: np.zeros((3, 3, 4)) for k in ARMS}
        for k, v in {"N128R": .02, "N512R": .06, "Z128R": .04, "Z512R": .11}.items():
            series[k].fill(v)
        result = dict(summarize(series))
        self.assertEqual(len(result), 23)
        self.assertAlmostEqual(result["(Z512R-N512R)-(Z128R-N128R)"]["mean"], .03)
        self.assertAlmostEqual(result["N512R-N128R"]["mean"], .04)
        self.assertAlmostEqual(result["Z512R-Z128R"]["mean"], .07)
        self.assertAlmostEqual(result["Z512R-N512R"]["mean"], .05)
        d = np.array([[-.08, -.01, .03, -.005]] * 3)
        self.assertTrue(evaluate_criteria(result, result, d, d)["joint"])
        d[:, 1] = -.09
        test = evaluate_criteria(result, result, d, d)
        self.assertTrue(test["budget_signal"])
        self.assertFalse(test["joint"])

    def test_worse_baseline_alone_is_not_a_budget_gain(self):
        series = {k: np.zeros((3, 3, 5)) for k in ARMS}
        series["N512R"].fill(-.12)
        series["Z512R"].fill(-.01)
        result = dict(summarize(series))
        d = np.array([[-.11, -.02, .05, -.01]] * 3)
        test = evaluate_criteria(result, result, d, d)
        self.assertTrue(test["interaction"])
        self.assertFalse(test["budget_signal"])
        self.assertFalse(test["joint"])
