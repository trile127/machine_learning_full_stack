"""Create local Compose secrets once, leaving existing deployments intact."""

import base64
import secrets
from pathlib import Path

directory = Path(__file__).resolve().parent / ".secrets"
directory.mkdir(mode=0o700, exist_ok=True)
for role in (
    "postgres",
    "mlflow",
    "airflow_db",
    "airflow_admin",
    "airflow_api",
    "airflow_jwt",
    "airflow_fernet",
    "airflow_conn",
):
    path = directory / role
    if not path.exists():
        with path.open("x", encoding="ascii") as f:
            if role == "airflow_conn":
                password = (directory / "airflow_db").read_text().strip()
                f.write(f"postgresql+psycopg2://airflow:{password}@airflow-db:5432/airflow")
            elif role == "airflow_fernet":
                f.write(base64.urlsafe_b64encode(secrets.token_bytes(32)).decode())
            else:
                f.write(secrets.token_hex(24))
        # The parent directory is private. Compose mounts individual files read-only.
        path.chmod(0o444)
