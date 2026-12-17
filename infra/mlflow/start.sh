#!/bin/sh
# MLflow tracking server entrypoint.
#
# Clients pin mlflow 3.x (requirements/roles/constraints.txt). A tracking
# database created by an older server must be migrated before `mlflow server`
# starts, otherwise the server refuses an out-of-date schema. A brand-new,
# empty database is initialised by the server itself, because `mlflow db
# upgrade` only migrates an existing schema.
#
# Required: MLFLOW_BACKEND_STORE_URI. Optional: MLFLOW_ARTIFACTS_DESTINATION
# (default s3://mlflow-artifacts), MLFLOW_PORT (5000), MLFLOW_WORKERS (2),
# MLFLOW_ALLOWED_HOSTS. Extra arguments are passed to `mlflow server`.
#
# mlflow 3.x rejects Host headers outside localhost and private IPs, so the
# service names that clients use (http://mlflow:5000) are allowed explicitly.
set -eu

: "${MLFLOW_BACKEND_STORE_URI:?MLFLOW_BACKEND_STORE_URI is required}"

# Exit 0: an MLflow schema exists (migrate it). Exit 3: empty database.
# Anything else (database unreachable, bad URI) stops the container.
set +e
python - <<'PY'
import os, sys
import sqlalchemy
engine = sqlalchemy.create_engine(os.environ["MLFLOW_BACKEND_STORE_URI"])
try:
    sys.exit(0 if sqlalchemy.inspect(engine).has_table("alembic_version") else 3)
finally:
    engine.dispose()
PY
state=$?
set -e
case "$state" in
  0) echo "Migrating the MLflow tracking schema"; mlflow db upgrade "$MLFLOW_BACKEND_STORE_URI" ;;
  3) echo "Empty tracking database; mlflow server creates the schema" ;;
  *) echo "Cannot inspect the tracking database" >&2; exit "$state" ;;
esac

exec mlflow server \
  --host 0.0.0.0 \
  --port "${MLFLOW_PORT:-5000}" \
  --workers "${MLFLOW_WORKERS:-2}" \
  --backend-store-uri "$MLFLOW_BACKEND_STORE_URI" \
  --serve-artifacts \
  --artifacts-destination "${MLFLOW_ARTIFACTS_DESTINATION:-s3://mlflow-artifacts}" \
  --allowed-hosts "${MLFLOW_ALLOWED_HOSTS:-mlflow,mlflow:*,mlflow.*,localhost,localhost:*,127.0.0.1,127.0.0.1:*,10.*,172.*,192.168.*}" \
  "$@"
