"""Read and validate the C-MAPSS sensor and remaining-life files."""

import numpy as np
import pandas as pd

from fleetwatch.paths import DATA_DIR


def read_cycles(split: str, dataset: int) -> pd.DataFrame:
    if split not in {"train", "test"} or dataset not in {1, 2, 3, 4}:
        raise ValueError("Expected a train or test split of FD001 through FD004.")
    path = DATA_DIR / f"{split}_FD{dataset:03d}.txt"
    values = np.loadtxt(path, ndmin=2)
    if values.shape[1] != 26 or not len(values) or not np.isfinite(values).all():
        raise ValueError(f"{path.name} must have 26 finite values per cycle.")
    ids = values[:, :2]
    if (ids < 1).any() or (ids != np.floor(ids)).any():
        raise ValueError(f"{path.name} has invalid unit or cycle numbers.")
    frame = pd.DataFrame(values)
    if set(frame[0]) != set(range(1, frame[0].nunique() + 1)):
        raise ValueError(f"{path.name} must use consecutive one-based unit numbers.")
    if frame.duplicated([0, 1]).any():
        raise ValueError(f"{path.name} has duplicate unit and cycle pairs.")
    return frame


def load_test_set(dataset: int) -> tuple[pd.DataFrame, np.ndarray]:
    test = read_cycles("test", dataset)
    rul = np.loadtxt(DATA_DIR / f"RUL_FD{dataset:03d}.txt", ndmin=1)
    n_units = test[0].nunique()
    if rul.shape != (n_units,) or not np.isfinite(rul).all() or (rul < 0).any():
        raise ValueError(
            f"FD{dataset:03d} requires one nonnegative RUL per test engine ({n_units})."
        )
    return test, rul
