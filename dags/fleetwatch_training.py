"""Train FleetWatch models or evaluate saved versions against FD001 through FD004."""

import json
import os
import subprocess
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from airflow.sdk import Param, dag, get_current_context, task
from airflow.sdk.exceptions import AirflowSkipException

MODELS = ["FD001", "FD002", "FD003", "FD004", "combined"]


def run_step(step, **kwargs):
    """Use pinned ML dependencies without passing database or Airflow credentials."""
    context = get_current_context()
    kwargs["run_id"] = context["run_id"]
    if step in {"train", "test"}:
        kwargs["task_id"] = context["ti"].task_id
    env = {
        k: os.environ[k]
        for k in (
            "MLFLOW_TRACKING_URI",
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MLFLOW_DISABLE_TELEMETRY",
            "PATH",
        )
        if k in os.environ
    }
    if password := os.getenv("MLFLOW_ADMIN_PASSWORD"):
        env.update(MLFLOW_TRACKING_USERNAME="admin", MLFLOW_TRACKING_PASSWORD=password)
    env.update(
        HOME="/tmp",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR="false",
        GIT_PYTHON_REFRESH="quiet",
    )
    with TemporaryDirectory() as tmp:
        output = Path(tmp) / "result.json"
        subprocess.run(
            ["/app/.venv/bin/python", "-m", "fleetwatch.worker", step, str(output)],
            cwd="/app",
            input=json.dumps(kwargs),
            text=True,
            env=env,
            check=True,
        )
        result = json.loads(output.read_text(encoding="utf-8"))
    run = result["parent_id"] if step == "prepare" else result
    print(
        f"MLflow run {run}  http://127.0.0.1:{os.getenv('MLFLOW_PORT', '5001')}/#/experiments/1/runs/{run}"
    )
    return result


@dag(
    dag_id="fleetwatch_training",
    description="Train up to five models, test each on all four files and compare in MLflow.",
    schedule=None,
    catchup=False,
    max_active_runs=1,
    max_active_tasks=3,
    default_args={"retries": 0, "execution_timeout": timedelta(minutes=30)},
    tags=["fleetwatch", "training", "mlflow"],
    params={
        "models": Param(
            MODELS,
            type="array",
            items={"type": "string", "enum": MODELS},
            uniqueItems=True,
            minItems=1,
            title="Training sets",
        ),
        "horizon": Param(30, type="integer", minimum=0, title="Failure horizon in cycles"),
        "evaluate_run": Param(
            None,
            type=["null", "string"],
            pattern="^[0-9a-f]{32}$",
            title="Existing MLflow parent ID (leave empty to train)",
        ),
    },
)
def training():
    @task(multiple_outputs=False)
    def prepare():
        params = get_current_context()["params"]
        return run_step(
            "prepare",
            models=params["models"],
            horizon=params["horizon"],
            evaluate_run=params.get("evaluate_run") or "",
        )

    @task
    def train(plan, name):
        if name not in plan["models"]:
            raise AirflowSkipException(f"{name} was not requested")
        if plan["saved"]:
            print(f"Reusing registered {name} without fitting")
            return plan["saved"][name]
        return run_step("train", name=name, horizon=plan["horizon"], parent_id=plan["parent_id"])

    @task
    def test(plan, training_run):
        return run_step("test", training_run=training_run, parent_id=plan["parent_id"])

    @task(trigger_rule="all_done")
    def compare(plan):
        if not plan:
            raise RuntimeError("Experiment preparation failed")
        ti = get_current_context()["ti"]
        children = {name: ti.xcom_pull(task_ids=f"test_{name}") for name in plan["models"]}
        return run_step("compare", plan=plan, children=children)

    plan = prepare()
    report = compare(plan)
    for name in MODELS:
        fitted = train.override(task_id=f"train_{name}")(plan, name)
        evaluated = test.override(task_id=f"test_{name}")(plan, fitted)
        evaluated >> report


training()
