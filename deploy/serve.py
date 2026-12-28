"""Synchronize the tracking role or start the local MLflow server."""

import os
import secrets
import sys
import tempfile
from pathlib import Path

import psycopg2
from psycopg2.extensions import encrypt_password


def sync_database(password):
    # Only the one-shot setup service can read the PostgreSQL administrator secret.
    with (
        psycopg2.connect(
            host="db",
            dbname="mlflow",
            user="postgres",
            password=Path("/run/secrets/postgres").read_text().strip(),
        ) as connection,
        connection.cursor() as cursor,
    ):
        verifier = encrypt_password(password, "mlflow", connection, algorithm="scram-sha-256")
        cursor.execute("ALTER ROLE mlflow PASSWORD %s", (verifier,))


password = (
    os.environ.pop("MLFLOW_DB_PASSWORD", "") or Path("/run/secrets/mlflow").read_text().strip()
)
if sys.argv[1:] == ["--sync-db"]:
    sync_database(password)
    sys.exit(0)

os.environ["PGPASSWORD"] = password
auth = []
if admin := os.environ.pop("MLFLOW_ADMIN_PASSWORD", ""):
    # This single-user login is recreated from configuration at every server start.
    # Experiment data and model versions remain in PostgreSQL and /artifacts.
    folder = Path(tempfile.mkdtemp(prefix="mlflow-login-"))
    config = folder / "auth.ini"
    config.write_text(
        "[mlflow]\ndefault_permission = NO_PERMISSIONS\n"
        f"database_uri = sqlite:///{folder}/users.db\n",
        encoding="utf-8",
    )
    os.environ.update(
        MLFLOW_AUTH_CONFIG_PATH=str(config),
        MLFLOW_AUTH_ADMIN_USERNAME="admin",
        MLFLOW_AUTH_ADMIN_PASSWORD=admin,
        MLFLOW_FLASK_SERVER_SECRET_KEY=secrets.token_hex(32),
    )
    auth = ["--app-name", "basic-auth"]
os.execvp(
    "mlflow",
    [
        "mlflow",
        "server",
        *auth,
        "--host",
        "0.0.0.0",
        "--port",
        "5000",
        "--workers",
        "2",
        "--backend-store-uri",
        "postgresql+psycopg2://mlflow@db:5432/mlflow",
        "--serve-artifacts",
        "--artifacts-destination",
        "file:///artifacts",
        "--allowed-hosts",
        "mlflow:5000,127.0.0.1:*,localhost:*",
    ],
)
