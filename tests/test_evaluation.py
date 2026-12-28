"""Regression tests for split isolation and pooled held-out metrics."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from fleetwatch.evaluation import evaluate, predict_test
from fleetwatch.training import build_labels, feature_columns


class DummyModel:
    def predict_proba(self, x):
        return np.column_stack([1 - x[:, 0], x[:, 0]])

    def predict(self, x):
        return (x[:, 0] > 0.5).astype(int)


class EvaluationTests(unittest.TestCase):
    def test_horizon_and_features(self):
        df = pd.DataFrame([[1, 1, 10, 3], [2, 1, 20, 3], [1, 32, 30, 3], [2, 31, 40, 3]])
        self.assertEqual(build_labels(df, 30).tolist(), [0, 1, 1, 1])
        self.assertEqual(feature_columns(df), [2])

    @patch("fleetwatch.evaluation.load_test_set")
    def test_same_unit_id_across_splits_and_pooled_counts(self, load):
        load.side_effect = [
            (pd.DataFrame([[1, 2, 0.9], [1, 1, 0.2]]), np.array([30])),
            (pd.DataFrame([[1, 1, 0.8], [2, 1, 0.2]]), np.array([31, 45])),
        ]
        bundle = {"model": DummyModel(), "feature_columns": [2], "horizon": 30}
        frame = pd.concat([predict_test(bundle, ds) for ds in [1, 2]], ignore_index=True)
        self.assertEqual(frame.actual.tolist(), [1, 0, 0, 0])
        scores = evaluate(frame)
        self.assertIsNone(scores["FD002"]["cycle"]["roc_auc"])
        self.assertEqual(scores["combined"]["cycle"]["accuracy"], 0.75)
        self.assertEqual(scores["combined"]["engine"]["count"], 3)
        self.assertEqual(scores["combined"]["engine"]["accuracy"], 2 / 3)
        self.assertEqual(scores["combined"]["engine"]["fp"], 1)

    @patch("fleetwatch.data.np.loadtxt")
    def test_misaligned_rul(self, load):
        load.side_effect = [np.array([[2, 1] + [0] * 24]), np.array([10])]
        with self.assertRaisesRegex(ValueError, "one-based"):
            predict_test({}, 1)


if __name__ == "__main__":
    unittest.main()
