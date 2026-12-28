"""Fail early on malformed C-MAPSS files."""

import unittest
from unittest.mock import patch

import numpy as np

from fleetwatch.data import load_test_set, read_cycles
from fleetwatch.training import fit_model


class DataTests(unittest.TestCase):
    @patch("fleetwatch.data.np.loadtxt")
    def test_invalid_sensor_rows(self, load):
        for invalid in (
            np.ones((1, 25)),
            np.full((1, 26), np.nan),
            np.ones((2, 26)),
            np.full((1, 26), 0.5),
        ):
            with self.subTest(shape=invalid.shape):
                load.return_value = invalid
                with self.assertRaises(ValueError):
                    read_cycles("train", 1)

    @patch("fleetwatch.data.np.loadtxt")
    def test_invalid_rul(self, load):
        for rul in ([1, 2], [-1], [np.inf]):
            load.side_effect = [np.ones((1, 26)), np.array(rul)]
            with self.assertRaisesRegex(ValueError, "RUL"):
                load_test_set(1)

    def test_invalid_training_request(self):
        for datasets, horizon in [([], 30), ([1, 1], 30), ([5], 30), ([1], -1)]:
            with self.assertRaises(ValueError):
                fit_model(datasets, horizon)
