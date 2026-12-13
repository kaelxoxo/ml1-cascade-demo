import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import app
from run_experiment import HierContext, PAIRS, margin


class GateTests(unittest.TestCase):
    def setUp(self):
        self.cascade = app.Cascade.__new__(app.Cascade)
        self.cascade.tau = 0.5
        self.cascade.lock = threading.Lock()
        self.cascade.encode = Mock(return_value=(np.array([[1.0]]), []))
        self.cascade.xgb = Mock()
        self.cascade.runner = Mock()
        self.cascade.runner.predict.return_value = np.array([[0.25, 0.75]])
        self.cascade.Xenc = np.array([[1.0], [2.0], [3.0]])
        self.cascade.y = np.array([0, 1, 1])
        self.cascade.nc = 2
        self.cascade.hc = SimpleNamespace(context=Mock(return_value=np.array([1, 2])))
        self.cascade.scores = Mock(return_value=(
            np.array([1, 2]), np.array([1, 2, 0]), [[1, 2]],
        ))

    def test_margin_uses_the_two_largest_probabilities(self):
        scores = np.array([[0.125, 0.625, 0.25], [0.5, 0.5, 0.0]])
        np.testing.assert_array_equal(margin(scores), [0.375, 0.0])

    def test_margin_at_threshold_skips_tabpfn(self):
        self.cascade.xgb.predict_proba.return_value = np.array([[0.75, 0.25]])
        result = self.cascade.predict({})
        self.assertFalse(result["xgb"]["deferred"])
        self.assertNotIn("tabpfn", result)
        self.assertEqual(result["final"]["p"], [0.75, 0.25])
        self.cascade.runner.predict.assert_not_called()

    def test_deferred_prediction_averages_both_models(self):
        self.cascade.xgb.predict_proba.return_value = np.array([[0.625, 0.375]])
        with patch.object(app, "K", 2):
            result = self.cascade.predict({})
        self.assertTrue(result["xgb"]["deferred"])
        self.assertEqual(result["tabpfn"]["p"], [0.25, 0.75])
        self.assertEqual(result["final"]["p"], [0.4375, 0.5625])
        self.cascade.runner.predict.assert_called_once()
        features, labels, query = self.cascade.runner.predict.call_args.args
        np.testing.assert_array_equal(features, [[2.0], [3.0]])
        np.testing.assert_array_equal(labels, [1, 1])
        np.testing.assert_array_equal(query, [[1.0]])


class ContextTests(unittest.TestCase):
    def test_child_match_only_counts_when_parent_matches(self):
        columns = [column for pair in PAIRS for column in pair]
        missing = [np.nan] * 4
        features = np.array([
            [0, 4, *missing],  # Matching child under a different parent.
            [1, 3, *missing],  # Parent match only.
            [1, 4, *missing],  # Parent and child match.
            [1, 4, *missing],  # Matching row outside the eligible pool.
        ])
        selector = HierContext(features, columns, [0, 1, 2], K=2, seed=2026)
        key = selector.key(features[3:4])[0]
        np.testing.assert_array_equal(key, [1, 4, -1, -1, -1, -1])
        self.assertEqual(set(selector.context(key)), {1, 2})


if __name__ == "__main__":
    unittest.main()
