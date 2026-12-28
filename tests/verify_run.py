"""Read-only integration check for a completed Docker run and its persisted records."""

import argparse
import ast
import os
import re
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from dotenv import dotenv_values

from fleetwatch.data import load_test_set
from fleetwatch.evaluation import evaluate
from fleetwatch.workflow import DATASETS, data_manifest


def verify(run_id: str):
    """Check the MLflow parent, Airflow task tags and all registered predictions."""
    settings = dotenv_values(Path(__file__).resolve().parents[1] / ".env", interpolate=False)
    port = int(os.getenv("MLFLOW_PORT") or settings.get("MLFLOW_PORT") or "5001")
    local_uri = f"http://127.0.0.1:{port}"
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI") or local_uri)
    password = os.getenv("MLFLOW_ADMIN_PASSWORD", settings.get("MLFLOW_ADMIN_PASSWORD"))
    if password and mlflow.get_tracking_uri() == local_uri:
        os.environ["MLFLOW_TRACKING_USERNAME"] = "admin"
        os.environ["MLFLOW_TRACKING_PASSWORD"] = password
    client = mlflow.MlflowClient()
    parent = client.get_run(run_id)
    assert parent.info.status == "FINISHED"
    assert parent.data.tags["airflow.dag_id"] == "fleetwatch_training"
    summary = mlflow.artifacts.load_dict(f"runs:/{run_id}/results.json")
    assert summary["airflow_run"] == parent.data.tags["airflow.run_id"]
    assert summary["mlflow_run"] == run_id
    assert {"comparison.html", "comparison.csv", "results.json"} <= {
        f.path for f in client.list_artifacts(run_id)
    }
    assert len(client.list_artifacts(run_id, "charts")) == 4
    assert {item["model"] for item in summary["results"]} == set(
        ast.literal_eval(parent.data.params["models"])
    )
    for item in summary["results"]:
        name = item["model"]
        run = client.get_run(item["mlflow_run"])
        assert (
            run.info.status == "FINISHED"
            and run.data.tags["mlflow.parentRunId"] == parent.info.run_id
        )
        test_sets = DATASETS["combined"]
        assert item["data_sha256"] == data_manifest(DATASETS[name], test_sets)
        assert run.data.tags["airflow.run_id"] == summary["airflow_run"]
        assert run.data.tags["airflow.test_task"] == f"test_{name}"
        if "source_parent" not in parent.data.tags:
            assert run.data.tags["airflow.train_task"] == f"train_{name}"
        else:
            assert run.data.tags["source_run"] == item["training_run"]
        uri = f"models:/FleetWatch-{name}/{item['registry_version']}"
        model = mlflow.sklearn.load_model(uri)
        predictions = pd.read_csv(client.download_artifacts(run.info.run_id, "predictions.csv.gz"))
        for dataset in test_sets:
            test, rul = load_test_set(dataset)
            rows = predictions.loc[predictions.dataset == f"FD{dataset:03d}"]
            x = test[item["params"]["features"]].to_numpy(dtype=float)
            np.testing.assert_allclose(model.predict_proba(x)[:, 1], rows.probability, atol=1e-12)
            np.testing.assert_array_equal(model.predict(x), rows.predicted)
            np.testing.assert_array_equal(
                rows.loc[rows.last_cycle].sort_values("unit").actual,
                rul <= item["params"]["horizon"],
            )
        for split, levels in evaluate(predictions).items():
            for level, scores in levels.items():
                for key, value in scores.items():
                    if value is not None:
                        metric = f"{'test' if split == 'combined' else split}_{level}_{key}"
                        np.testing.assert_allclose(run.data.metrics[metric], value)
        print(f"{name} verified {len(predictions):,} predictions, metrics and Airflow tags")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id", help="MLflow parent run ID")
    run_id = parser.parse_args().run_id
    if not re.fullmatch(r"[a-f0-9]{32}", run_id):
        parser.error("Use a 32-character MLflow parent run ID")
    verify(run_id)
