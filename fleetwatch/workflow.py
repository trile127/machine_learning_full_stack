"""MLflow-backed training, held-out evaluation and reporting for Airflow."""

import json
import os
from hashlib import sha256

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from fleetwatch.evaluation import evaluate, predict_test
from fleetwatch.paths import DATA_DIR, ROOT
from fleetwatch.report import comparison_report
from fleetwatch.training import fit_model

EXPERIMENT = "FleetWatch"
DATASETS = {f"FD{i:03d}": [i] for i in range(1, 5)}
DATASETS["combined"] = [1, 2, 3, 4]


def setup_tracking():
    if not os.getenv("MLFLOW_TRACKING_URI"):
        raise RuntimeError("Set MLFLOW_TRACKING_URI before running a task.")
    return mlflow.set_experiment(EXPERIMENT)


def data_manifest(datasets: list[int], test_sets: list[int] | None = None) -> dict:
    return {
        path.name: sha256(path.read_bytes()).hexdigest()
        for kind in ("train", "test", "RUL")
        for dataset in (datasets if kind == "train" else test_sets or datasets)
        for path in [DATA_DIR / f"{kind}_FD{dataset:03d}.txt"]
    }


def metric_rows(results: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"model": result["model"], "test": split, "level": level, **scores}
            for result in results
            for split, levels in result["test"].items()
            for level, scores in levels.items()
        ]
    )


def report_html(table: pd.DataFrame, horizon: int) -> str:
    parts = [
        f"""<style>
    .fleet {{font: 15px/1.5 system-ui,sans-serif;color:#162f42;background:white;padding:24px;overflow:auto}}
    .fleet table {{border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}}
    .fleet td,.fleet th {{text-align:right;padding:7px 10px;border-bottom:1px solid #d9e2e7}}
    .fleet th {{background:#154863;color:white}} .fleet tr:nth-child(even) {{background:#edf6f6}}
    </style><div class="fleet"><h1>FleetWatch &middot; Held-out results</h1>
    <p>Failure within {horizon} cycles &middot; Logistic regression &middot; Cutoff 0.5</p>
    <p>Precision, recall and F1 describe the failure class. Combined scores pool predictions
    across FD001&ndash;FD004. A dash means ROC AUC is undefined.</p>"""
    ]
    for level, title in [("engine", "Last cycle of each engine"), ("cycle", "All recorded cycles")]:
        view = table.loc[table.level == level].drop(columns="level")
        parts.append(f"<h2>{title}</h2>")
        parts.append(view.to_html(index=False, border=0, float_format="{:.4f}".format, na_rep="-"))
    return "".join(parts) + "</div>"


def prepare(run_id: str, models: list[str], horizon: int, evaluate_run: str) -> dict:
    """Open a parent run that spans independent Airflow task processes."""
    if not models or len(set(models)) != len(models) or not set(models).issubset(DATASETS):
        raise ValueError("Choose distinct models from FD001, FD002, FD003, FD004 and combined.")
    if horizon < 0:
        raise ValueError("Use a nonnegative horizon.")
    experiment = setup_tracking()
    saved = {}
    tags = {"airflow.run_id": run_id, "airflow.dag_id": "fleetwatch_training"}
    if evaluate_run:
        original = mlflow.get_run(evaluate_run)
        if (
            original.info.status != "FINISHED"
            or original.data.tags.get("source_parent")
            or original.info.experiment_id != experiment.experiment_id
        ):
            raise ValueError("Select a finished FleetWatch training parent run.")
        previous = mlflow.artifacts.load_dict(f"runs:/{evaluate_run}/results.json")
        for item in previous["results"]:
            if item["model"] in models and item["params"]["horizon"] == horizon:
                saved[item["model"]] = item["mlflow_run"]
        if set(saved) != set(models):
            raise ValueError("The requested models and horizon must match the training run.")
        tags["source_parent"] = evaluate_run

    client = mlflow.MlflowClient()
    parent = client.create_run(experiment.experiment_id, run_name=run_id, tags=tags)
    parent_id = parent.info.run_id
    try:
        client.log_param(parent_id, "models", models)
        client.log_param(parent_id, "horizon", horizon)
        for source in ("pyproject.toml", "uv.lock"):
            client.log_artifact(parent_id, str(ROOT / source), artifact_path="source")
        for source in (ROOT / "fleetwatch").glob("*.py"):
            client.log_artifact(parent_id, str(source), artifact_path="source/fleetwatch")
        client.log_artifact(
            parent_id, "/opt/airflow/dags/fleetwatch_training.py", artifact_path="source/dags"
        )
    except Exception:
        client.set_terminated(parent_id, status="FAILED")
        raise
    return {"parent_id": parent_id, "models": models, "horizon": horizon, "saved": saved}


def train_model(run_id: str, task_id: str, name: str, horizon: int, parent_id: str) -> str:
    setup_tracking()
    datasets = DATASETS[name]
    tags = {"airflow.run_id": run_id, "airflow.train_task": task_id, "model": name}
    with mlflow.start_run(run_name=name, parent_run_id=parent_id, tags=tags) as run:
        bundle, training, example = fit_model(datasets, horizon)
        model = bundle["model"]
        params = {
            "datasets": [f"FD{i:03d}" for i in datasets],
            "horizon": horizon,
            "threshold": 0.5,
            "features": bundle["feature_columns"],
            "scaler": "StandardScaler",
            **model.named_steps["logreg"].get_params(),
        }
        info = mlflow.sklearn.log_model(
            model,
            name=name,
            input_example=example,
            metadata={"feature_columns": bundle["feature_columns"], "horizon": horizon},
            pip_requirements=mlflow.sklearn.get_default_pip_requirements(include_skops=True),
        )
        mlflow.log_params(params)
        mlflow.log_metrics(training)
        restored = mlflow.sklearn.load_model(info.model_uri)
        if not np.allclose(restored.predict_proba(example), model.predict_proba(example)):
            raise RuntimeError(f"Logged model differs from fitted pipeline for {name}")
        version = mlflow.register_model(info.model_uri, f"FleetWatch-{name}")
        record = {
            "model": name,
            "mlflow_run": run.info.run_id,
            "model_uri": info.model_uri,
            "model_id": info.model_id,
            "registry_version": version.version,
            "params": params,
            "train": training,
            "data_sha256": data_manifest(datasets, DATASETS["combined"]),
        }
        mlflow.log_dict(record, "training.json")
        mlflow.log_dict(record["data_sha256"], "data_sha256.json")
        return run.info.run_id


def test_model(run_id: str, task_id: str, training_run: str, parent_id: str) -> str:
    setup_tracking()
    original = mlflow.get_run(training_run)
    if original.info.status != "FINISHED" or original.data.tags.get("source_run"):
        raise ValueError("Select a finished model training run.")
    files = {f.path for f in mlflow.MlflowClient().list_artifacts(training_run)}
    artifact = "training.json" if "training.json" in files else "results.json"
    source = mlflow.artifacts.load_dict(f"runs:/{training_run}/{artifact}")
    name = source["model"]
    datasets = DATASETS[name]
    params = source["params"]
    horizon = params["horizon"]
    test_sets = DATASETS["combined"]
    manifest = data_manifest(datasets, test_sets)
    if params["threshold"] != 0.5 or any(
        manifest.get(k) != v for k, v in source["data_sha256"].items()
    ):
        raise ValueError(f"Data or threshold changed since training {name}")
    same_run = original.data.tags.get("mlflow.parentRunId") == parent_id
    tags = {"airflow.run_id": run_id, "airflow.test_task": task_id, "model": name}
    options = (
        {"run_id": training_run} if same_run else {"run_name": name, "parent_run_id": parent_id}
    )
    with mlflow.start_run(**options) as run:
        mlflow.set_tags(tags)
        folder = ROOT / "results" / parent_id / name
        folder.mkdir(parents=True, exist_ok=True)
        registry_version = int(source["registry_version"])
        uri = f"models:/FleetWatch-{name}/{registry_version}"
        model = mlflow.sklearn.load_model(uri)
        bundle = {
            "model": model,
            "dataset": datasets,
            "horizon": horizon,
            "feature_columns": params["features"],
        }
        if not same_run:
            mlflow.set_tags({"source_run": training_run, "source_model": uri})
            mlflow.log_params(params)
            mlflow.log_metrics(source["train"])
            mlflow.log_dict(manifest, "data_sha256.json")
        mlflow.log_param("test_sets", "FD001,FD002,FD003,FD004")
        joblib.dump(bundle, folder / "model.joblib")
        predictions = pd.concat([predict_test(bundle, i) for i in test_sets], ignore_index=True)
        predictions.to_csv(folder / "predictions.csv.gz", index=False)
        tests = evaluate(predictions)
        # Use common metric keys for the five primary scores in the MLflow comparison.
        metrics = {
            f"{'test' if split == 'combined' else split}_{level}_{metric}": value
            for split, levels in tests.items()
            for level, scores in levels.items()
            for metric, value in scores.items()
            if value is not None
        }
        mlflow.log_metrics(metrics, model_id=source.get("model_id") if same_run else None)
        result = {
            "model": name,
            "airflow_run": run_id,
            "airflow_task": task_id,
            "mlflow_run": run.info.run_id,
            "model_uri": uri,
            "registry_version": registry_version,
            "training_run": training_run,
            "artifacts": folder.relative_to(ROOT).as_posix(),
            "params": params,
            "train": source["train"],
            "test": tests,
            "data_sha256": manifest,
        }
        mlflow.log_dict(result, "results.json")
        mlflow.log_artifacts(str(folder))
        mlflow.log_text(report_html(metric_rows([result]), horizon), "scores.html")
        return run.info.run_id


def compare(run_id: str, plan: dict, children: dict) -> str:
    """Fail the whole run if a requested model failed to produce a complete result."""
    setup_tracking()
    parent_id = plan["parent_id"]
    horizon = plan["horizon"]
    with mlflow.start_run(run_id=parent_id) as parent:
        folder = ROOT / "results" / parent_id
        results = []
        for name in plan["models"]:
            child = children.get(name)
            if not child:
                raise RuntimeError(
                    f"Missing test results for {name}. Inspect the Airflow task log."
                )
            run = mlflow.get_run(child)
            if (
                run.info.status != "FINISHED"
                or run.data.tags.get("mlflow.parentRunId") != parent_id
                or run.data.tags.get("model") != name
            ):
                raise ValueError(f"Invalid MLflow child for {name}")
            result = mlflow.artifacts.load_dict(f"runs:/{child}/results.json")
            results.append(result)
            if not (folder / name / "predictions.csv.gz").exists():
                (folder / name).mkdir(parents=True, exist_ok=True)
                mlflow.MlflowClient().download_artifacts(
                    child, "predictions.csv.gz", str(folder / name)
                )
        table = metric_rows(results)
        report = comparison_report(table, folder, horizon)
        for plot in folder.glob("*.png"):
            mlflow.log_artifact(str(plot), artifact_path="charts")
        for level in ("engine", "cycle"):
            subset = table[(table.test == "combined") & (table.level == level)]
            mlflow.set_tag(f"best_{level}_f1", subset.loc[subset.f1.idxmax(), "model"])
        table.to_csv(folder / "comparison.csv", index=False)
        (folder / "comparison.html").write_text(
            '<!doctype html><meta charset="utf-8"><title>FleetWatch results</title>' + report,
            encoding="utf-8",
        )
        mlflow.log_artifact(str(folder / "comparison.csv"))
        mlflow.log_artifact(str(folder / "comparison.html"))
        print(table.to_string(index=False, float_format="{:.4f}".format))
        print(f"Results: {folder}")
        print(f"MLflow run: {parent.info.run_id}")
        summary = {
            "airflow_run": run_id,
            "mlflow_run": parent.info.run_id,
            "comparison": (folder / "comparison.html").relative_to(ROOT).as_posix(),
            "results": results,
        }
        (folder / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        mlflow.log_dict(summary, "results.json")
        return parent_id
