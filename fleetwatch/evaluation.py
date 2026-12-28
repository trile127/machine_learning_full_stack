"""
Test the logistic regression engine-failure model created by fleetwatch.training.

The model answers a binary question per cycle: "will this engine fail within
the next `horizon` cycles (default 30)?"

How the test labels are built (test trajectories stop BEFORE failure):
  - test_FDxxx.txt ends some cycles before the engine actually fails, and
    RUL_FDxxx.txt gives the true remaining useful life after the last
    recorded cycle of each engine.
  - Estimated RUL at cycle t of engine u:
        RUL(u, t) = RUL_true(u) + (last_recorded_cycle(u) - t)
  - True label: 1 if RUL(u, t) <= horizon, else 0.

Run from the project root with uv in Windows PowerShell or Ubuntu Bash.
  uv run --locked python -m fleetwatch.evaluation              # test on FD004
  uv run --locked python -m fleetwatch.evaluation --dataset 1  # test on FD001
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score

from fleetwatch.data import load_test_set
from fleetwatch.paths import MODEL_OUT


def predict_test(bundle: dict, dataset: int) -> pd.DataFrame:
    """Score a single split before pooling, since unit IDs restart in each file."""
    test, rul = load_test_set(dataset)
    last_cycle = test.groupby(0)[1].transform("max")
    remaining = test[0].map(pd.Series(rul, index=range(1, len(rul) + 1))) + (last_cycle - test[1])
    X = test[bundle["feature_columns"]].to_numpy(dtype=float)
    model = bundle["model"]
    return pd.DataFrame(
        {
            "dataset": f"FD{dataset:03d}",
            "unit": test[0].astype(int),
            "cycle": test[1].astype(int),
            "last_cycle": test[1] == last_cycle,
            "rul": remaining,
            "actual": (remaining <= bundle.get("horizon", 30)).astype(int),
            "predicted": model.predict(X),
            "probability": model.predict_proba(X)[:, 1],
        }
    )


def levels(predictions: pd.DataFrame):
    yield "cycle", predictions
    yield "engine", predictions.loc[predictions["last_cycle"]]


def metrics_for(rows: pd.DataFrame) -> dict:
    actual, predicted = rows["actual"], rows["predicted"]
    report = classification_report(
        actual, predicted, labels=[0, 1], output_dict=True, zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    return {
        "count": len(rows),
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": report["1"]["precision"],
        "recall": report["1"]["recall"],
        "f1": report["1"]["f1-score"],
        "roc_auc": (
            float(roc_auc_score(actual, rows["probability"])) if actual.nunique() == 2 else None
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def evaluate(predictions: pd.DataFrame) -> dict:
    """Compute each split and the pooled metrics from the actual predictions."""
    groups = {name: group for name, group in predictions.groupby("dataset")}
    if len(groups) > 1:
        groups["combined"] = predictions
    return {
        name: {level: metrics_for(rows) for level, rows in levels(group)}
        for name, group in groups.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=int,
        default=4,
        help="CMAPSS dataset the model was trained on (default: 4)",
    )
    parser.add_argument(
        "--model", type=Path, default=MODEL_OUT, help="path of the saved model bundle"
    )
    args = parser.parse_args()

    bundle = joblib.load(args.model)
    horizon = bundle.get("horizon", 30)
    trained_on = bundle.get("dataset", [args.dataset])
    if isinstance(trained_on, int):  # older bundles stored a single int
        trained_on = [trained_on]
    if args.dataset not in trained_on:
        names = ", ".join(f"FD{d:03d}" for d in trained_on)
        print(f"WARNING: model was trained on {names} but you are testing on FD{args.dataset:03d}")

    predictions = predict_test(bundle, args.dataset)
    print(f"Tested on FD{args.dataset:03d}, failure within {horizon} cycles")
    for level, rows in levels(predictions):
        metrics = metrics_for(rows)
        print(f"\n{level.title()}-level evaluation (n={len(rows):,})")
        print(
            classification_report(
                rows["actual"],
                rows["predicted"],
                labels=[0, 1],
                target_names=["no failure", "failure"],
                digits=3,
                zero_division=0,
            )
        )
        print("ROC AUC:", metrics["roc_auc"])
        print(
            "Confusion matrix:",
            "  ".join(f"{key.upper()}={metrics[key]}" for key in ("tn", "fp", "fn", "tp")),
        )


if __name__ == "__main__":
    main()
