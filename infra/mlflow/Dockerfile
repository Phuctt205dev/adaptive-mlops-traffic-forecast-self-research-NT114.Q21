# syntax=docker/dockerfile:1.7
# MLflow tracking server. The version matches the clients pinned in
# requirements/roles/constraints.txt (mlflow==3.14.0); boto3 talks to MinIO
# and psycopg2 to PostgreSQL. start.sh migrates an existing tracking schema
# (`mlflow db upgrade`) before the server starts.
FROM docker.io/library/python:3.11.13-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/tmp

COPY requirements/roles/constraints.txt /tmp/requirements/constraints.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install -c /tmp/requirements/constraints.txt \
    mlflow==3.14.0 \
    boto3 \
    psycopg2-binary==2.9.10 \
    && rm -rf /tmp/requirements

COPY --chmod=0755 infra/mlflow/start.sh /usr/local/bin/mlflow-start

RUN useradd --uid 10001 --gid 0 --no-create-home --home-dir /tmp mlflow
USER 10001:0
WORKDIR /tmp

EXPOSE 5000
ENTRYPOINT ["/usr/local/bin/mlflow-start"]
