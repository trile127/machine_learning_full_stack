"""Tests for held-out model comparisons."""

import unittest

import pandas as pd

from fleetwatch.report import paired_interval, pooled


class ComparisonTests(unittest.TestCase):
    def test_paired_bootstrap_matches_ids_even_when_unsorted(self):
        rows = pd.DataFrame(
            {
                "dataset": ["FD001", "FD002"],
                "unit": [1, 1],
                "actual": [1, 0],
                "predicted": [1, 0],
            }
        )
        other = rows.iloc[::-1].copy()
        self.assertEqual(paired_interval(rows, other), (0, 0))
        other["predicted"] = 0
        self.assertEqual(paired_interval(rows, other), (1, 1))
        with self.assertRaisesRegex(ValueError, "identical engines"):
            paired_interval(rows, other.iloc[:1])

    def test_pooled_ranking_does_not_mix_splits_or_levels(self):
        results = pd.DataFrame(
            [
                ["FD001", "FD001", "engine", 0.99],
                ["FD001", "combined", "cycle", 0.95],
                ["FD001", "combined", "engine", 0.6],
                ["combined", "combined", "engine", 0.8],
            ],
            columns=["model", "test", "level", "f1"],
        )
        self.assertEqual(list(pooled(results, "engine").index), ["combined", "FD001"])
        self.assertEqual(list(pooled(results, "cycle").index), ["FD001"])
