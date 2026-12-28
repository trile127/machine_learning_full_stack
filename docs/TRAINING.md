# FleetWatch developer workshop

**Your assignment** is to decide whether one model trained on all four datasets should replace a model trained on FD004 alone. You’ll run the system, trace one prediction, investigate a failure and support your recommendation with evidence.

This workshop assumes you can read Python, use a terminal and follow a web request. You can start without experience in machine learning or Airflow. Allow about 90 minutes, plus the first Docker build. Run commands from the folder that contains `compose.yaml`. Choose Windows PowerShell or Ubuntu Bash for each exercise. Commands marked for both systems work in either shell.

| Stage | What you’ll be able to do |
| --- | --- |
| [1. Start the system](#1-start-the-system) | Find each service and check its health |
| [2. Debug a small workflow](#2-debug-a-small-workflow) | Read task logs and decide when to retry |
| [3. Trace a sensor reading](#3-trace-a-sensor-reading) | Explain how FleetWatch decides what counts as a failure |
| [4. Train one model](#4-train-one-model) | Follow an Airflow request into Python and MLflow |
| [5. Compare five models](#5-compare-five-models) | Read the report and check the numbers yourself |
| [6. Repeat an evaluation](#6-repeat-an-evaluation) | Reuse a saved model and verify its predictions |
| [7. Make a small change](#7-make-a-small-change) | Add a test and choose which services to rebuild |

Keep a scratch file for the Airflow run ID, MLflow parent ID and FD004 model version. You’ll need them again in step 6. Keep passwords out of your notes.

## 1. Start the system

Think of FleetWatch as a web application that runs background jobs. You submit work through Airflow. The browser can close while the work continues. MLflow gives you a second web interface where you can inspect what each job produced.

![Airflow schedules Python tasks that read engine files and save results in MLflow and on disk.](diagrams/services.svg)

### Check your tools and inputs

You need Docker with Linux containers, Docker Compose v2 and Python 3. On Ubuntu, install any missing tools with `sudo apt update && sudo apt install acl curl`. The setup grants Airflow user ID `50000` write access to `results/`. See the [setup guide](../README.md#prerequisites) for file names and ports.

**Windows PowerShell**

```powershell
docker compose version
python --version
Get-ChildItem data/cmapss -Filter '*_FD00?.txt' | Select-Object Name
```

**Ubuntu Bash**

```bash
docker compose version
python3 --version
ls -1 data/cmapss/*_FD00?.txt
```

Expect three files per dataset for FD001 through FD004. The training files contain complete engine histories. The test files stop before failure. The RUL files tell you how many cycles each test engine had left at its last reading. RUL means **remaining useful life**.

### Start Docker services

If the stack is already running, skip straight to `docker compose ps`.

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

Open [Airflow](http://127.0.0.1:8080/) as `admin` and [MLflow](http://127.0.0.1:5001/) in another tab. If you set [optional passwords](../README.md#optional-passwords), use the dashboard password for each service. Both usernames are `admin`. If you used the generated Airflow password, read it in a private terminal.

**Windows PowerShell**

```powershell
Get-Content -Raw deploy/.secrets/airflow_admin
```

**Ubuntu Bash**

```bash
cat deploy/.secrets/airflow_admin
printf '\n'
```

### Inspect the service boundary

Run these read-only requests. You can also open the URLs in your browser’s Network panel to inspect their responses.

**Windows PowerShell**

```powershell
$health = Invoke-RestMethod http://127.0.0.1:8080/api/v2/monitor/health
$health.scheduler.status
$health.dag_processor.status
Invoke-RestMethod http://127.0.0.1:5001/health
```

**Ubuntu Bash**

```bash
curl -fsS http://127.0.0.1:8080/api/v2/monitor/health | python3 -c '
import json, sys
health = json.load(sys.stdin)
print(health["scheduler"]["status"])
print(health["dag_processor"]["status"])
'
curl -fsS http://127.0.0.1:5001/health
printf '\n'
```

Expect two `healthy` values and `OK`. A working web page alone tells you little about whether the scheduler can start a task.

Open [compose.yaml](../compose.yaml). Find the port mapping for `mlflow` and the scheduler’s `MLFLOW_TRACKING_URI`. Your browser uses port 5001 on the host. The task uses `http://mlflow:5000` on Docker’s tracking network. Inside the scheduler container, `localhost` refers to that container itself.

**Check your understanding.** Where would you look for a task that never started? Start in Airflow. Its PostgreSQL database holds task states. MLflow has a separate database for experiment records and a separate volume for files such as models and reports.

## 2. Debug a small workflow

Airflow calls a workflow a **directed acyclic graph**, or **DAG**. Each box is a task. An arrow means one task depends on another. The graph has no loops. A retry runs another attempt of the same task.

Open [fleetwatch_release](http://127.0.0.1:8080/dags/fleetwatch_release). This exercise uses [16 sample scores](../data/batches/demo.json). It does not train or deploy a model.

1. Select **Trigger**. Keep `batch` set to `demo`, `problem` to `none` and `cutoff` to `0.30`.
2. Open the run graph. Follow `read_batch` → `check_batch`. Once the checks pass, the two rules can run independently.
3. Open the `compare` task log. Find the number of engines each rule flagged.
4. Repeat with `cutoff` set to `0.60`. Predict whether the list will grow or shrink before you check the log.

| Proposed cutoff | Current rule at 0.70 | Proposed rule | Decision |
| --- | ---: | ---: | --- |
| 0.30 | 3 | 8 | HOLD |
| 0.60 | 3 | 4 | CHECK OUTCOMES |

The team can review four engines. Fitting that limit tells you the workload is manageable. You still need actual outcomes to judge whether the warnings were useful.

### Cause two controlled failures

Keep the batch set to `demo`. These options simulate faults without editing any files.

| Set `problem` to | Look for | Why it happens |
| --- | --- | --- |
| `temporary` | The first `read_batch` attempt fails. Airflow waits at least 10 seconds and tries once more. | The simulated timeout happens only on the first attempt. |
| `bad_score` | `check_batch` fails. The comparison cannot run. | The exercise inserts a score of 1.5. A valid score ranges from 0 to 1. |

The second run intentionally stays failed. Start a fresh run with `problem` set to `none` to confirm recovery.

Read [the DAG](../dags/fleetwatch_release.py) and [the rule checks](../fleetwatch/release.py). Find the retry setting in the first file and the score range check in the second. This is the same division you might use between a job queue and a service function.

## 3. Trace a sensor reading

A **cycle** is one operating step. A **feature** is an input the model can use. A **label** is the known outcome you want the model to learn.

**Windows PowerShell**

```powershell
$row = (Get-Content data/cmapss/test_FD001.txt -TotalCount 1).Trim() -split '\s+'
$row.Count
$row[0..1]
Get-Content data/cmapss/RUL_FD001.txt -TotalCount 1
```

**Ubuntu Bash**

```bash
awk 'NR == 1 { print NF; print $1; print $2; exit }' data/cmapss/test_FD001.txt
head -n 1 data/cmapss/RUL_FD001.txt
```

The first row has 26 values. The first two identify engine 1 and cycle 1. The next three are operating settings, followed by 21 sensor readings. The first RUL value is 112.

**Where does 112 belong?** It belongs to engine 1 at its last recorded cycle, which is cycle 31. For an earlier row, add the cycles between that row and the final reading.

| Engine 1 in FD001 | Calculation | Remaining life | Failure within 30 cycles? |
| --- | --- | ---: | --- |
| Cycle 1 | 112 + (31 − 1) | 142 | No |
| Cycle 31 | 112 + (31 − 31) | 112 | No |

For a training engine, the final cycle is the failure cycle. If it fails at cycle 80, cycle 49 has 31 cycles left and cycle 50 has 30. Only the second reading falls inside the 30-cycle window.

Follow the code in this order.

1. [data.py](../fleetwatch/data.py) checks the column count, engine IDs and duplicate readings. It expects one RUL value per test engine.
2. [training.py](../fleetwatch/training.py) calculates labels separately for each dataset. Engine numbers restart in each file. Combining files first could mix different engines with the same ID.
3. [evaluation.py](../fleetwatch/evaluation.py) reconstructs test labels using the calculation above. The model never gets the RUL values as inputs.

**Checkpoint.** Why keep test readings away from model fitting? If you use the test data to learn the input scales or pick features, information from the evaluation has already influenced the model. That makes the test less useful as evidence about new engines.

## 4. Train one model

Open [fleetwatch_training](http://127.0.0.1:8080/dags/fleetwatch_training). Select **Trigger**, choose only `FD004`, keep the horizon at 30 and leave **Existing MLflow parent ID** empty. This creates a new registered model version.

![Five training branches share a preparation step and a final comparison.](diagrams/training.svg)

Look for four successful tasks. The other eight should be skipped.

| Task | What happens | What to inspect |
| --- | --- | --- |
| `prepare` | Checks your inputs and opens the experiment’s parent run | Airflow run ID and MLflow link |
| `train_FD004` | Fits the model and registers a version | Training log, selected features and version |
| `test_FD004` | Loads that version and tests it on all four files | Metrics and compressed predictions |
| `compare` | Checks that the requested results exist and writes the report | Parent run and `comparison.html` |

### Follow the request through the code

1. In [fleetwatch_training.py](../dags/fleetwatch_training.py), find `params`. The trigger form supplies these values. Find `get_current_context()` to see how a running task reads them.
2. Find `run_step()`. It starts a Python process with the model dependencies and sends JSON through standard input. A temporary file carries back the result. This keeps Airflow’s packages separate from the model’s packages.
3. Open [worker.py](../fleetwatch/worker.py). Its `STEPS` dictionary maps the string `train` to `train_model`. Follow that function into [workflow.py](../fleetwatch/workflow.py).
4. Find `fit_model()` in [training.py](../fleetwatch/training.py). The scaler puts measurements on comparable scales. Logistic regression uses those measurements to estimate failure risk. Balanced class weights give the less common outcome more influence during fitting.
5. Return to `train_model()`. It saves the pipeline, reloads it and compares example predictions before registration. Airflow passes the resulting run ID to the test task through **XCom**, its store for small messages. MLflow holds the model itself.

**Two controls to keep separate.** The horizon defines the event you want to predict. The model’s 0.5 cutoff turns its score into a warning. The practice DAG’s cutoff changes only the sample exercise.

### Match the records across the two dashboards

In the `compare` task log, follow the MLflow link. Find **FleetWatch**, then expand the parent to see its FD004 child. In MLflow, an **artifact** is a saved file.

| Identifier | What it identifies | Where you use it |
| --- | --- | --- |
| Airflow run ID | One execution of a workflow | Match the parent name or `airflow.run_id` tag in MLflow |
| MLflow parent ID | The entire comparison | Repeat the evaluation or open the local results folder |
| MLflow child ID | One model’s work in that comparison | Look up scores, predictions and input file hashes |
| Model name and version | The exact fitted pipeline | Confirm which model was tested, such as `FleetWatch-FD004` version 4 |

Write down your IDs. The version numbers in your installation may differ from the examples.

## 5. Compare five models

Start a new training run. Select all five models, keep the horizon at 30 and leave the parent ID empty. Airflow allows up to three tasks at a time. A queued task can be waiting for a free slot. All 12 tasks should eventually succeed.

Copy this run’s **MLflow parent ID** from the parent page. Run the commands for your system and paste the ID when prompted.

**Windows PowerShell**

```powershell
$parent = Read-Host 'MLflow parent ID'
$folder = Join-Path results $parent
$run = Get-Content -Raw "$folder/manifest.json" | ConvertFrom-Json
$run.results | Format-Table model, registry_version, mlflow_run
$scores = Import-Csv "$folder/comparison.csv"
$scores | Where-Object { $_.test -eq 'combined' -and $_.level -eq 'engine' } |
    Sort-Object { [double]$_.f1 } -Descending |
    Format-Table model, count, accuracy, precision, recall, f1, fp, fn
```

**Ubuntu Bash**

```bash
read -r -p 'MLflow parent ID ' parent
python3 - "$parent" <<'PY'
import csv
import json
import sys
from pathlib import Path

folder = Path("results") / sys.argv[1]
run = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
print("model", "registry_version", "mlflow_run")
for model in run["results"]:
    print(model["model"], model["registry_version"], model["mlflow_run"])

with (folder / "comparison.csv").open(newline="", encoding="utf-8") as file:
    scores = [row for row in csv.DictReader(file)
              if row["test"] == "combined" and row["level"] == "engine"]
columns = "model count accuracy precision recall f1 fp fn".split()
print(*columns)
for row in sorted(scores, key=lambda row: float(row["f1"]), reverse=True):
    print(*(row[key] for key in columns))
PY
```

Open `comparison.html` in that folder. The CSV contains 50 rows of scores. Five models each have four individual test sets plus a pooled result, each measured at two levels. The 20 individual model and test-set pairs answer how well each model works across datasets.

- **Engine** counts the last reading of each engine once. Use this when deciding which engines to review today.
- **Cycle** counts every reading. Use this when studying repeated monitoring. An engine with a long history contributes more readings.

### Check a result by hand

Here are the engine counts from the [saved comparison](model-review.md). Try calculating the first row’s precision and recall before reading the answers.

| Model | Correct warnings (TP) | False alarms (FP) | Missed failures (FN) | Correct non-warnings (TN) |
| --- | ---: | ---: | ---: | ---: |
| FD004 | 148 | 50 | 11 | 498 |
| Combined | 144 | 48 | 15 | 500 |

| Measure | Calculation for FD004 | Meaning |
| --- | --- | --- |
| Accuracy | (148 + 498) / 707 = **91.37%** | Share of all decisions that were correct |
| Precision | 148 / (148 + 50) = **74.75%** | Share of warnings that were correct |
| Recall | 148 / (148 + 11) = **93.08%** | Share of impending failures caught |
| F1 | 2 × 148 / (2 × 148 + 50 + 11) = **82.91%** | A score that rewards both precision and recall |

**Make a recommendation.** FD004 caught four more failures at the cost of two more false alarms. Its engine F1 led by 0.86 percentage points. The [report code](../fleetwatch/report.py) repeatedly samples the same engines for both models to see how much this gap varies. The estimated 95% interval ran from −0.79 to +2.66 points. Either model could lead on a different sample.

For a single review per engine, FD004 is a reasonable candidate when missing a failure is costly. For continuous monitoring, the combined model led on cycle F1. Before deploying either, agree on the review budget and check the decision on fresh engines. These test files have already influenced model selection.

## 6. Repeat an evaluation

Suppose someone asks whether yesterday’s model still produces the same results. Training again would create a new version. Instead, reuse the pipeline you saved in step 5.

1. Record the FD004 version from the table in step 5.
2. Trigger `fleetwatch_training` with only `FD004` selected. Keep the same horizon. Enter the step 5 parent ID in **Existing MLflow parent ID**.
3. Open the `train_FD004` log. It should say the task is reusing the model. Open the new MLflow child and check its `source_run` and `source_model` tags.
4. Verify the new parent ID differs from the original. The FD004 registry version should be unchanged. Compare `test_engine_f1` across the two children.

For a deeper check, use uv on the host. The verifier reloads registered models, recalculates predictions and compares them with the saved results. Run it only against your trusted local MLflow store.

**Windows PowerShell**

```powershell
$evaluation = Read-Host 'New MLflow evaluation parent ID'
uv run --locked python -m tests.verify_run $evaluation
```

**Ubuntu Bash**

```bash
read -r -p 'New MLflow evaluation parent ID ' evaluation
uv run --locked python -m tests.verify_run "$evaluation"
```

With the original four test files, expect **104,897 predictions** for the one-model evaluation. A full five-model verification checks 524,485 predictions.

### Diagnose a mismatch

| Symptom | First check | Why |
| --- | --- | --- |
| The DAG is missing | Run `docker compose exec airflow-api airflow dags list-import-errors` | A Python import error can prevent Airflow from loading a DAG. |
| A run stays queued | Check the scheduler health from step 1 and look for another active training run. | This DAG permits one active run at a time. |
| Preparation rejects a saved run | Check the ID, horizon and selected models. | The ID must belong to a completed training parent that contains the requested models. |
| Testing reports changed data | Compare the original child’s `data_sha256.json` with the input files. | A hash is a fingerprint of the file contents. Even a formatting change can alter it. Restore the original inputs for an exact replay. |
| A version exists but the report is missing | Open the first failed test task and then `compare`. | Registration happens before testing. A missing result prevents a complete comparison. |

## 7. Make a small change

**Exercise.** A reviewer wants to know whether the practice rule warns on a score exactly equal to the cutoff. Write a test that documents the current behavior. Keep this exercise separate from the trained model’s decision rule.

1. Open [test_workflow.py](../tests/test_workflow.py). Find the existing threshold test. It covers a score on the boundary and one just below it.
2. Add this method inside `WorkflowTests`. It also covers a score above the cutoff and checks that the IDs come back in sorted order.

```python
    def test_review_list_includes_the_boundary_and_sorts_ids(self):
        scores = {"E03": 0.85, "E02": 0.60, "E01": 0.59}
        self.assertEqual(flag_engines(scores, 0.60), ["E02", "E03"])
```

3. Run the test suite from the project root.

**Windows PowerShell and Ubuntu Bash**

```sh
docker compose run --rm --build tests
```

4. In your new test only, change the expected list to `["E03"]`. Run the tests again. Read the difference between the actual and expected lists.
5. Inspect `flag_engines()` in [release.py](../fleetwatch/release.py). The comparison uses `>=`, so E02 belongs on the list. Restore the correct expectation and confirm the suite passes.

### Decide what to rebuild

| If you changed | What to do |
| --- | --- |
| A file under `tests/` | Rebuild and run the test service as above. |
| A DAG under `dags/` | Let the DAG processor reload it. Check for import errors and inspect the graph. |
| Code under `fleetwatch/`, dependencies or the Dockerfile | Wait for active jobs to finish. Repeat the build and startup commands in step 1. |
| Training data | Keep the old files for reproducibility. Start a new training run and record which data changed. |

## Finish the assignment

Write a short pull request comment answering these questions. Include a link to your MLflow parent run.

1. Which model would you investigate for one decision per engine? How many more failures did it catch, and how many extra reviews did it create?
2. Would your choice change if every cycle triggered a decision? Which metric supports your answer?
3. How did you confirm that the repeat evaluation used exactly the same model version?
4. Which failure was safe to retry, and which required a data correction?

**Answer check.** In the saved example, FD004 produced 198 warnings versus 192 for the combined model. The six extra reviews correspond to four more correct warnings and two more false alarms. The combined model led on cycle F1, 56.85% versus 55.55%. A repeat evaluation should point to the same registered version under a new parent. A temporary timeout can recover on retry. An invalid score needs correction.

If you started the services just for this workshop, run `docker compose stop` when you finish. Keep the volumes so you can revisit your results.

[Architecture](../ARCHITECTURE.md) · [Operations and recovery](operations.md) · [Practice workbook](FleetWatch.html) · [Back to the README](../README.md)
