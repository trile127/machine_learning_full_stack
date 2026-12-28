# FleetWatch

FleetWatch uses simulated turbofan engine data to answer one question. **Will this engine fail within the next 30 operating cycles?** You can change the number of cycles when you start a run.

[Get started](#get-started) · [FAQ](#faq) · [Architecture](ARCHITECTURE.md) · [Model review](docs/model-review.md)

**New to the project?** Follow the [developer workshop](docs/TRAINING.md) to debug a practice workflow, train and compare models, and write your first test.

## What the project does

FleetWatch trains five models on NASA’s C-MAPSS data. Four models each learn from one dataset, FD001 through FD004. The fifth, `combined`, learns from all four.

FleetWatch tests every model on the same four test files. That gives you 20 comparisons. You can see how well each model works on engines from other datasets and whether combining the training data helps.

- **Apache Airflow** runs the steps and shows which ones succeeded, failed or were skipped.
- **MLflow** saves each model version, its settings, predictions and scores.
- **The comparison report** charts accuracy, precision, recall and F1 for each model.

## Prerequisites

- **On Windows**, use Docker Desktop with Linux containers and PowerShell.
- **On Ubuntu**, use Docker Engine with Bash and permission to run Docker commands. The setup uses `setfacl` to give Airflow write access to the results folder. If the command is missing, run `sudo apt update && sudo apt install acl`.
- Docker Compose v2 on either system. Run `docker compose version` to check.
- Python 3 on your computer to create the initial passwords and keys. Docker supplies the model and Airflow dependencies. You do not need a GPU.
- Free local ports `8080` for Airflow and `5001` for MLflow. See the [FAQ](#faq) if either port is busy.
- The 12 original C-MAPSS text files in `data/cmapss/`. For each dataset, you need three files.

| Example for FD001 | What the file contains |
| --- | --- |
| `train_FD001.txt` | Engine readings up to failure |
| `test_FD001.txt` | Readings that stop before failure |
| `RUL_FD001.txt` | Remaining useful life in cycles for each test engine at its last reading |

Check that the same three files exist for FD002, FD003 and FD004. Keep the original filenames and row order.

## Get started

### Optional passwords

Use the private `.env` file beside `compose.yaml`. If it is missing, copy [.env.example](.env.example) to `.env`. You can skip this step to keep the defaults. Set any combination of the three values. Use different strong passwords inside the single quotes.

```dotenv
AIRFLOW_ADMIN_PASSWORD=''
MLFLOW_ADMIN_PASSWORD=''
MLFLOW_DB_PASSWORD=''
```

| Setting | When you set it | When you leave it blank |
| --- | --- | --- |
| `AIRFLOW_ADMIN_PASSWORD` | Sets the Airflow **admin** login each time setup runs. | Keeps the current password or generates one on first setup. |
| `MLFLOW_ADMIN_PASSWORD` | Requires **admin** and this password for the MLflow dashboard and API. | Allows local access without a login. |
| `MLFLOW_DB_PASSWORD` | Sets the PostgreSQL password for the `mlflow` database role. | Uses the generated password in `deploy/.secrets/mlflow`, including after you clear an override. |

Keep `.env` private. Git ignores it. Only commit the empty template. Compose can show the values in its configuration and container details. Avoid sharing that output. The optional MLflow login is for a single local user.

On first setup, continue below. After editing passwords on an existing installation, wait for active jobs to finish. Run this command in **Windows PowerShell or Ubuntu Bash** to apply the changes.

```sh
docker compose up -d --no-build --wait --wait-timeout 240
```

### 1. Start the services

Open a terminal in the folder that contains `compose.yaml`. Run only the block for your system. Commands marked for both systems work unchanged. On Ubuntu, the permission command gives Airflow’s container user (ID `50000`) access to `results/` without changing the folder owner.

**Windows PowerShell**

```powershell
python deploy/init_secrets.py
docker compose build mlflow airflow-scheduler
docker compose up -d --no-build --wait --wait-timeout 240
docker compose ps
```

**Ubuntu Bash**

```bash
python3 deploy/init_secrets.py
mkdir -p results
sudo setfacl -m u:50000:rwx results
docker compose build mlflow airflow-scheduler
docker compose up -d --no-build --wait --wait-timeout 240
docker compose ps
```

The first command creates missing credentials and keeps existing ones. The Airflow services share the image you build for the scheduler. The long-running services should show `healthy`. The two setup services, `airflow-init` and `mlflow-db-init`, exit after they finish.

### 2. Sign in to Airflow

Open [Airflow](http://127.0.0.1:8080/) and sign in as **admin**. Use your configured password. If you used the generated password, run this command in a private terminal to see it.

**Windows PowerShell**

```powershell
Get-Content -Raw deploy/.secrets/airflow_admin
```

**Ubuntu Bash**

```bash
cat deploy/.secrets/airflow_admin
printf '\n'
```

If you changed your password, use the new one. The file only holds the initial password.

### 3. Train and test the models

1. Open [fleetwatch_training](http://127.0.0.1:8080/dags/fleetwatch_training). Airflow calls a workflow a **DAG**.
2. Select **Trigger**. For your first run, keep all five training sets selected, leave the horizon at `30` and leave the existing MLflow parent ID empty.
3. Submit the run and open its graph. A full run has 12 tasks. It prepares the experiment, trains and tests five models, then compares the results.

The run is complete when `compare` succeeds. Both workflows start manually.

### 4. Find your report

Open the `compare` task log and follow the MLflow link. You can also open [MLflow](http://127.0.0.1:5001/), select **FleetWatch** and find the run whose name matches the Airflow run ID.

The **parent run** represents the whole experiment. Expand it to see one **child run** per model. Under the parent’s **Artifacts** tab, open `comparison.html` for charts and tables or download `comparison.csv` for the scores. You can also open `results/<MLflow-parent-id>/comparison.html` on your computer.

Use the **engine** table for one decision per engine. Use the **cycle** table to see how a model performs across all readings. Compare models on the same test file and at the same level.

| Score | Question it answers |
| --- | --- |
| Accuracy | How often was the prediction correct? |
| Precision | Of the warnings the model gave, how many were correct? |
| Recall | Of the cases near failure, how many did the model catch? |
| F1 | How well did the model balance precision and recall? |

### Example report

FD004 had the highest F1 for a single decision per engine. The combined model led when scoring every cycle. The [model review](docs/model-review.md) shows results for all four test files and explains how close the two models were.

![Report comparing five models across 707 engines. FD004 detected 148 of 159 impending failures and reached 82.91% F1.](docs/screenshots/engine-summary.png)

## FAQ

### How do I train just one model?

In **Training sets**, select only the model you want, such as `FD004` or `combined`. Airflow skips the other branches. The selected model still runs against all four test files.

### Can I test an existing model without training it again?

Yes. In MLflow, copy the 32-character run ID of the original training **parent**. Paste it into **Existing MLflow parent ID** when you trigger the DAG. Use the same horizon and select models from that run. FleetWatch saves a new evaluation and keeps the original model versions.

### Why does the report have two meanings for combined?

A **combined model** learned from all four training files. A **combined test score** includes predictions from all four test files. Every model gets a combined test score.

### What if a dashboard port is busy?

Set `AIRFLOW_PORT` or `MLFLOW_PORT` in a file named `.env` beside `compose.yaml`. For example, add `AIRFLOW_PORT=8081`. Repeat the startup command in step 1 and open the dashboard on the new port.

### What if a task fails or the DAG is missing?

Open the first failed task’s log in Airflow. Check the input filenames and write access to `results/`. If the DAG is missing, run the import check below. See [operations](docs/operations.md) for more checks.

**Windows PowerShell and Ubuntu Bash**

```sh
docker compose exec airflow-api airflow dags list-import-errors
```

### Can I try Airflow without training a model?

Trigger [fleetwatch_release](http://127.0.0.1:8080/dags/fleetwatch_release). It compares two warning rules using 16 made-up scores. The [practice workbook](docs/FleetWatch.html) walks you through the exercise.

### How do I stop and restart FleetWatch?

Run `docker compose stop` to stop the services. Run `docker compose up -d --no-build --wait --wait-timeout 240` to restart them. Keep the Docker volumes and `deploy/.secrets/`. Removing them can erase your history or prevent access to it.

## Check your installation

Run the automated tests with `docker compose run --rm --build tests`. To check a completed Airflow run, install uv and copy the parent run ID from MLflow. Paste it at the prompt.

**Windows PowerShell**

```powershell
$parent = Read-Host 'MLflow parent run ID'
uv run --locked python -m tests.verify_run $parent
```

**Ubuntu Bash**

```bash
read -r -p 'MLflow parent run ID ' parent
uv run --locked python -m tests.verify_run "$parent"
```

The verifier reloads the registered models and checks their predictions, scores and links to Airflow. See [Architecture](ARCHITECTURE.md) for the data flow and [Operations](docs/operations.md) for backups and upgrades.
