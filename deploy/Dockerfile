FROM ghcr.io/astral-sh/uv:0.9.26@sha256:9a23023be68b2ed09750ae636228e903a54a05ea56ed03a934d00fe9fbeded4b AS uv
FROM python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2 AS base
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PATH="/app/.venv/bin:$PATH" \
    HOME=/tmp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MLFLOW_DISABLE_TELEMETRY=true

FROM base AS dependencies
COPY --from=uv /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --extra server --no-dev --no-install-project --link-mode copy

FROM base AS runtime
RUN groupadd -g 10001 fleet && useradd -u 10001 -g fleet -M -s /usr/sbin/nologin fleet \
    && install -d -o fleet -g fleet /app/results /artifacts
COPY --from=dependencies /app/.venv /app/.venv
COPY pyproject.toml uv.lock ./
COPY fleetwatch/ fleetwatch/
COPY deploy/serve.py deploy/serve.py
USER 10001:10001
CMD ["python", "deploy/serve.py"]

FROM apache/airflow:3.4.1-python3.12@sha256:b988b8debfe3aa993395fb5d276547e50c0e4dd38f53ecac457cb38586b8e3e7 AS airflow
# Keep the estimator's locked dependencies isolated from the Airflow runtime.
COPY --from=runtime /app /app
COPY dags/ /opt/airflow/dags/
ENV PYTHONPATH=/app OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MLFLOW_DISABLE_TELEMETRY=true
RUN /app/.venv/bin/python -c "import mlflow, sklearn, matplotlib, pandas"

FROM runtime AS checks
COPY tests/ tests/
CMD ["python", "-m", "unittest", "discover", "-v"]
