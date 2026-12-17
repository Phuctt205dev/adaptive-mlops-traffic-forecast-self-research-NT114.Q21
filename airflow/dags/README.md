# Airflow DAGs

This directory is the single source of the DAGs used by docker-compose (mounted
at `/opt/airflow/dags`), by the image built from `infra/airflow/Dockerfile`,
and by the Kubernetes overlays.

`k8s/base/airflow-dags/` keeps byte-identical copies only because kustomize
cannot read files outside a kustomization root. After editing a DAG here, run:

```sh
cp airflow/dags/*.py k8s/base/airflow-dags/
```

`tests/test_deployment_hardening.py` fails while the copies differ.

Production on RKE2 does not use these files: its CD installs
`deployment/rke2/runtime/traffic_region_training_cloud.py` as the training DAG.

Note: `traffic_region_training.py` calls `/api/v1/internal/training-runs/{id}/execute/*`
and `/finalize`. Those routes live in `backend/app/api/routes/internal_training.py`,
which the current API router does not mount, so this legacy DAG only works with
an API build that mounts them. `traffic_region_drift_monitoring.py` calls the
mounted `/api/v1/internal/drift/check` routes.
