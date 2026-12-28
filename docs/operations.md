# FleetWatch operations

## Deployment

Follow the [setup instructions](../README.md). The Airflow API, DAG processor, scheduler with LocalExecutor, and triggerer share a dedicated PostgreSQL metadata database and task log volume. The initialization container migrates the schema and creates the initial admin account when absent. Only the scheduler mounts the input datasets and writes results. Its tasks launch a separate pinned Python environment under `/app/.venv`. DAG parsing needs no ML dependencies.

MLflow has a separate PostgreSQL database and serves artifacts over its tracking API. Preserving the existing database and artifact volumes keeps the historical experiments and registered models accessible. The previous privileged development cluster is stopped. Its historical volumes, local caches and exports were retained separately.

Airflow and MLflow publish only to loopback. Set `AIRFLOW_PORT` and `MLFLOW_PORT` to change the default ports 8080 and 5001. No service uses a privileged container or the Docker socket. Use this deployment on a trusted host. Access to DAG code permits code execution as the scheduler user. Before sharing the stack, add authenticated TLS ingress, least-privilege accounts, managed secrets, monitoring, protected backups and recovery tests.

## Passwords

See [optional passwords](../README.md#optional-passwords) for the three independent settings. Keep the local `.env` file private and include it with encrypted credential backups. Variables exported in your terminal take precedence over the same entries in `.env`. Use `docker compose config --quiet` to validate the configuration without printing passwords.

MLflow has no login by default. When enabled, its single-user login store is recreated from the configured password on each server start. Additional UI users and their permission changes do not persist. The experiment database and model files persist separately. Airflow tasks and the local verifier use the dashboard credentials automatically.

The database setup service applies the selected PostgreSQL role password before MLflow starts. Update other direct database clients separately if you use them. Keep the original generated secret files even when you set overrides.

## Inspect runs

Run these commands from the folder containing `compose.yaml`. The Ubuntu health check uses `curl`. If needed, install it with `sudo apt install curl`.

**Windows PowerShell**

```powershell
docker compose ps
Invoke-RestMethod http://127.0.0.1:8080/api/v2/monitor/health
docker compose exec airflow-api airflow dags list-import-errors
docker compose exec airflow-api airflow dags list-runs fleetwatch_training
docker compose logs --tail 100 airflow-scheduler airflow-dag-processor mlflow
```

**Ubuntu Bash**

```bash
docker compose ps
curl -fsS http://127.0.0.1:8080/api/v2/monitor/health | python3 -m json.tool
docker compose exec airflow-api airflow dags list-import-errors
docker compose exec airflow-api airflow dags list-runs fleetwatch_training
docker compose logs --tail 100 airflow-scheduler airflow-dag-processor mlflow
```

Use the Airflow graph and logs to diagnose a failing task. Match the Airflow run ID to the MLflow parent name or `airflow.run_id` tag. The child tags `airflow.train_task` and `airflow.test_task` identify the corresponding tasks. Rescoring records the original run and model URI. Look for a successful comparison and finished parent. A registered version may exist before testing completes.

A normal task failure makes the comparison fail if a required result is missing. An interrupted scheduler or unavailable tracking service can leave an open MLflow run. Reconcile that record against the Airflow logs before relaunching. A new full trigger trains new versions. To repeat only testing, use the saved training parent ID. The synthetic [practice DAG](http://127.0.0.1:8080/dags/fleetwatch_release) accepts a simulated temporary failure with one retry or a bad score that fails validation.

## Back up and recover

| Volume or path | Contents |
| --- | --- |
| `fleetwatch_database`, `fleetwatch_artifacts` | MLflow metadata, registry and artifacts |
| `fleetwatch_airflow-database`, `fleetwatch_airflow-logs` | Airflow metadata, users and task logs |
| `data/`, `results/` | Host inputs and per-parent exports |
| `deploy/.secrets/` | Database credentials, Airflow keys and initial admin password |

1. Pause triggers, let active jobs finish, and stop the API, scheduler, triggerer, DAG processor and MLflow before copying their stores.
2. With PostgreSQL still running, use the commands below to make logical backups. Copy them to protected storage.
3. Stop the stack and take a coordinated snapshot of named volumes, data, results and project files. Back up the secret files separately in encrypted storage. Keep the original Fernet key.
4. Restore matching snapshots on an isolated host. For logical restores use PostgreSQL's `pg_restore` against fresh databases with the same roles while application services are stopped. Restore matching artifacts and logs.
5. Check all service health indicators and verify a known parent with `tests.verify_run` before accepting jobs.

The `/tmp` paths are inside the database containers. Docker copies each backup to the current folder on your computer.

**Windows PowerShell and Ubuntu Bash**

```sh
docker compose exec -T db pg_dump -U postgres -Fc -d mlflow -f /tmp/mlflow.dump
docker compose cp db:/tmp/mlflow.dump ./mlflow.dump
docker compose exec -T airflow-db pg_dump -U airflow -Fc -d airflow -f /tmp/airflow.dump
docker compose cp airflow-db:/tmp/airflow.dump ./airflow.dump
```

Use `docker compose stop` for routine shutdown. Removing volumes destroys history. Editing a local password file alone does not rotate an existing database role. Keep the Airflow connection file in sync with its database password. The setup script creates missing files and leaves existing files alone.

## Updates

Changes to `dags/` are picked up by the DAG processor. Rebuild the shared images after changes to `fleetwatch/`, dependencies or the Dockerfile. Review pinned image digests and the uv lockfile. Back up the stores and test schema migrations on a restored copy before upgrading. Run the tests in the README after deployment.
