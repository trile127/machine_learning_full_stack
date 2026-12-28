# FleetWatch architecture

FleetWatch runs batch experiments on one computer. Airflow decides when each task runs. The Python code trains and tests the models. MLflow keeps the evidence for each comparison. A successful run produces a report. It does not deploy a model or send alerts.

For setup, follow the [README](README.md). For backups and upgrades, see [Operations](docs/operations.md).

## How the services connect

![Airflow starts Python tasks that read engine data, save local reports and exchange models and scores with MLflow.](docs/diagrams/services.svg)

[Open the service diagram at full size](docs/diagrams/services.html)

[Docker Compose](compose.yaml) starts the services. Airflow and MLflow use separate PostgreSQL databases. The web interfaces listen on the local computer. Neither database publishes a host port.

| Service | Responsibility |
| --- | --- |
| `airflow-init` | Updates the Airflow database, creates the admin account if needed and applies the optional password. It then exits. |
| `mlflow-db-init` | Sets the MLflow database role password before the tracking server starts. It then exits. |
| `airflow-api` | Shows the dashboard on port 8080 and handles requests from running tasks. |
| `airflow-dag-processor` | Reads the workflow definitions in [dags/](dags/) and makes them available to Airflow. |
| `airflow-scheduler` | Starts tasks in local processes using Airflow’s LocalExecutor. It can read the input files and write results. |
| `airflow-triggerer` | Watches for events on behalf of tasks that pause while waiting. |
| `airflow-db` | Stores Airflow users, workflow definitions, run history and task states. |
| `mlflow` | Tracks experiments, saves model versions and serves reports. Your browser connects on port 5001. Tasks use `http://mlflow:5000` inside Docker. |
| `db` | Stores MLflow run details, parameters, metrics and model registry records. |

## What happens during a training run

The [training workflow](dags/fleetwatch_training.py) runs on request. It allows one active run and up to three active tasks at a time. The five branches can run independently.

![Airflow prepares the run, trains and tests the five selected models, then compares the results.](docs/diagrams/training.svg)

[Open the training workflow at full size](docs/diagrams/training.html)

1. **Prepare.** The task checks the model selection and failure horizon. It opens an MLflow parent run and saves the settings, source code and dependency files.
2. **Train.** Each selected branch fits a model and saves it in an MLflow child run. The task reloads the saved model and checks that it reproduces the example predictions before registering a version.
3. **Test.** Each branch loads its registered version and checks the data files against the recorded file hashes. It predicts outcomes for all four test files and saves the predictions and scores.
4. **Compare.** The final task waits for all branches to finish. It checks that every requested model has a successful child run under the correct parent. It then writes the charts, tables and report.

If you supply an earlier training parent ID, the train tasks return the saved model references. The test tasks write new evaluation records. This preserves the original training results and avoids creating duplicate model versions.

The [practice workflow](dags/fleetwatch_release.py) is separate. It checks a batch of 16 scores and compares two alert thresholds. It never changes a registered model.

## How the model makes a prediction

[Training](fleetwatch/training.py) uses each engine’s last training cycle as its failure point. [Evaluation](fleetwatch/evaluation.py) uses the remaining useful life supplied for each test engine. For earlier readings, it adds the cycles between that reading and the final recorded reading.

For example, suppose an engine has 20 cycles left at its final reading. Ten cycles earlier, it had 30 cycles left. With the default 30-cycle horizon, both readings count as positive cases.

Three choices affect how you should read the results.

- **Engine identity.** Engine numbers start again in each dataset. FleetWatch calculates remaining life within each file before combining rows.
- **Model inputs.** The model uses operating settings and sensor readings. Training excludes engine IDs, cycle numbers and constant columns. It learns how to scale the inputs from training data and applies the same scaling to test data.
- **Warning rule.** Each model uses logistic regression with balanced class weights and a probability cutoff of 0.5. The horizon defines what counts as an upcoming failure. The cutoff determines when the model issues a warning.

The [report](fleetwatch/report.py) ranks models by F1 using the final reading for each engine. It also reports scores across all cycles. Longer engine histories carry more weight in the cycle scores. A pooled score uses all predictions together, so larger test files contribute more.

## How tasks share data

The [Dockerfile](deploy/Dockerfile) keeps the model’s Python packages separate from Airflow’s packages. The DAG starts [worker.py](fleetwatch/worker.py) in the model environment. The worker reads a small JSON request and returns a run ID or a plan for the next tasks.

Airflow passes those values between tasks through its built-in message store, called XCom. The model files and prediction tables stay in MLflow and the results folder. If a local prediction file is missing, the comparison task can download it from the corresponding MLflow child run.

| To find | Look in |
| --- | --- |
| Task status and logs | Airflow’s run graph and task logs |
| Experiment settings, source snapshot and comparison | MLflow parent run |
| A model’s training data hashes, parameters, scores and predictions | MLflow child run and registered model version |
| A local copy of the report and the list of model runs | `results/<MLflow-parent-id>/comparison.html` and `manifest.json` |
| Each model’s local files | `results/<MLflow-parent-id>/<model>/` |
| Persistent service data | Docker volumes for Airflow logs, both databases and MLflow artifacts |

## How to trace a failed comparison

Start with the first failed task in the Airflow graph. A skipped branch is normal when you select only some models. If a requested result is missing, the comparison fails to prevent an incomplete ranking.

1. Copy the Airflow run ID. Find the MLflow parent with that name or the matching `airflow.run_id` tag.
2. Expand the parent. Use the child’s `airflow.train_task` or `airflow.test_task` tag to match it to the Airflow logs. For a repeat evaluation, `source_run` identifies the original model run.
3. Check the parent status and report. A model can appear in the registry before testing finishes. Registration alone does not confirm that the comparison succeeded.

## Where to make changes

Edit [the DAG](dags/fleetwatch_training.py) to change task order or trigger fields. Edit [workflow.py](fleetwatch/workflow.py) to change what MLflow records. The DAG processor reads changes under `dags/` automatically. Rebuild the images after editing `fleetwatch/`, the Dockerfile or the locked dependencies.

This deployment assumes a trusted local computer. MLflow requires a login only when you set `MLFLOW_ADMIN_PASSWORD`. Airflow passes that login to its model tasks. Anyone who can edit DAG files can run code through Airflow. Review the [deployment safeguards](docs/operations.md) before giving other people access.
