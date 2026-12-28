"""
Train a logistic regression model that predicts whether a jet engine will
fail within the next N cycles (default: 30).

Data format (see data/cmapss/readme.txt):
  - Each row of train_FDxxx.txt is one operational-cycle snapshot of one
    engine, with 26 space-separated columns:
      col 0  : unit (engine) number
      col 1  : time, in cycles
      col 2-4  : operational settings 1-3
      col 5-25 : sensor measurements 1-21
  - Training engines run until failure: the last recorded cycle of each unit
    is its failure cycle. Therefore the remaining useful life (RUL) at cycle
    t of engine u is:  RUL(u, t) = last_cycle(u) - t
  - Label for a row: 1 if RUL <= horizon (the engine WILL fail within the
    next `horizon` cycles), otherwise 0.

Run from the project root with uv in Windows PowerShell or Ubuntu Bash.
  uv run --locked python -m fleetwatch.training                # all four datasets
  uv run --locked python -m fleetwatch.training --dataset 1    # FD001 only
  uv run --locked python -m fleetwatch.training --dataset 2 4  # FD002 and FD004
  uv run --locked python -m fleetwatch.training --horizon 20   # 20-cycle window
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from fleetwatch.data import read_cycles
from fleetwatch.paths import MODEL_OUT


def build_labels(df: pd.DataFrame, horizon: int) -> np.ndarray:
    """Binary labels: 1 if the engine fails within `horizon` cycles.

    Must be computed per dataset: unit numbers repeat across datasets, so
    engines from different datasets must never be grouped together.
    """
    # RUL at each row = last cycle of that engine - current cycle.
    last_cycle = df.groupby(0)[1].transform("max")
    rul = last_cycle - df[1]
    return (rul <= horizon).astype(int).to_numpy()


def feature_columns(df: pd.DataFrame) -> list:
    """Column indices usable as features.

    Features: operational settings + sensor readings. The unit number and
    the cycle index are excluded (they identify the record, not engine
    health). Columns constant in the given data are dropped automatically.
    """
    # Candidate features: everything except unit (col 0) and time (col 1).
    candidates = [c for c in df.columns if c >= 2]
    return [c for c in candidates if df[c].nunique() > 1]


def fit_model(datasets: list[int], horizon: int):
    """Return the portable model bundle, training statistics and a signature example."""
    if horizon < 0:
        raise ValueError("The horizon must be nonnegative.")
    if not datasets or len(set(datasets)) != len(datasets):
        raise ValueError("Provide at least one dataset and no duplicates.")

    # Load every selected dataset. Labels are computed per dataset (unit
    # numbers repeat across datasets), then everything is merged.
    frames, labels = [], []
    engines = 0
    for ds in datasets:
        df = read_cycles("train", ds)
        y_ds = build_labels(df, horizon)
        engines += df[0].nunique()
        frames.append(df)
        labels.append(y_ds)
        print(
            f"Dataset FD{ds:03d}: {len(df):,} cycles from "
            f"{df[0].nunique()} engines, "
            f"{y_ds.sum():,} positive rows ({100 * y_ds.mean():.1f}%)"
        )

    combined = pd.concat(frames, ignore_index=True)
    feature_cols = feature_columns(combined)
    X = combined[feature_cols].to_numpy(dtype=float)
    y = np.concatenate(labels)
    if np.unique(y).size != 2:
        raise ValueError("Training requires both failure and healthy cycles. Check the horizon.")

    print(
        f"\nCombined training set: {len(y):,} cycles, {len(feature_cols)} "
        f"features (settings + sensors)"
    )
    print(
        f"Label 'fails within {horizon} cycles': "
        f"{y.sum():,} positive / {len(y):,} rows "
        f"({100 * y.mean():.1f}% positive)"
    )

    # Logistic regression on standardized features. Sensors have very
    # different scales, so scaling is required. class_weight='balanced'
    # compensates for the strongly imbalanced labels.
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("logreg", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]
    )
    model.fit(X, y)

    train_acc = model.score(X, y)
    print(f"Training accuracy: {train_acc:.3f}")

    bundle = {
        "model": model,
        "feature_columns": feature_cols,
        "horizon": horizon,
        "dataset": datasets,
    }
    stats = {
        "train_cycles": len(y),
        "train_engines": int(engines),
        "train_positives": int(y.sum()),
        "train_accuracy": float(train_acc),
    }
    return bundle, stats, X[:3].copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=int,
        nargs="+",
        choices=[1, 2, 3, 4],
        default=[1, 2, 3, 4],
        help="CMAPSS dataset numbers to train on (default: all four)",
    )
    parser.add_argument(
        "--horizon", type=int, default=30, help="failure window in cycles (default: 30)"
    )
    parser.add_argument(
        "--model-out", type=Path, default=MODEL_OUT, help="where to save the trained model"
    )
    args = parser.parse_args()

    bundle, _, _ = fit_model(args.dataset, args.horizon)
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.model_out)
    print(f"Saved model to {args.model_out}")


if __name__ == "__main__":
    main()
