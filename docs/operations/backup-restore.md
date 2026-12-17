# Backup and restore: PostgreSQL and MinIO

Manifests: `k8s/base/backup.yaml` (included by the `local`, `eks`, `k3s` and
`k3s-core` overlays). On a cluster that is not rendered from these overlays
(the RKE2 production cluster), apply the file directly:

```sh
kubectl apply -f k8s/base/backup.yaml
```

Both jobs read the existing `traffic-secrets` Secret.

## What is backed up

| Job | Schedule (UTC) | What | Where | Retention |
| --- | --- | --- | --- | --- |
| `postgres-backup` | 02:30 daily | `pg_dump --format=custom` of `traffic_management`, `mlflow`, `airflow`, plus `pg_dumpall --globals-only` (roles) | MinIO `backups/postgres/<YYYYMMDDTHHMMSSZ>/` | `BACKUP_RETENTION_DAYS` (7) |
| `minio-offsite-mirror` | 03:30 daily, **suspended by default** | every bucket: `traffic-datasets`, `traffic-models`, `mlflow-artifacts`, `dvc-storage`, `backups` | an S3-compatible target outside the cluster | lifecycle rule on the target |

One PostgreSQL instance holds the API, MLflow and Airflow databases, so one
dump job covers all three. Each dump is checked with `pg_restore --list` before
it is uploaded.

The dumps are stored in MinIO, which lives on the same cluster. They protect
against bad migrations, deleted rows and a broken PostgreSQL volume, but not
against losing the node or the MinIO volume. Enable the off-site mirror for
that.

## Enable the off-site mirror

1. Create a bucket on the target (AWS S3, Backblaze B2, another MinIO, ...)
   and credentials that can write to it. Add a lifecycle rule on the target
   to expire old objects, because the mirror never deletes.
2. Create the Secret (values are examples):

   ```sh
   kubectl -n traffic-mlops create secret generic traffic-backup-target \
     --from-literal=BACKUP_S3_ENDPOINT=https://s3.ap-southeast-1.amazonaws.com \
     --from-literal=BACKUP_S3_ACCESS_KEY=... \
     --from-literal=BACKUP_S3_SECRET_KEY=... \
     --from-literal=BACKUP_S3_BUCKET=traffic-mlops-backups
   ```

3. Unsuspend the CronJob and run it once:

   ```sh
   kubectl -n traffic-mlops patch cronjob minio-offsite-mirror -p '{"spec":{"suspend":false}}'
   kubectl -n traffic-mlops create job --from=cronjob/minio-offsite-mirror minio-mirror-manual
   kubectl -n traffic-mlops logs -f job/minio-mirror-manual
   ```

## Check that backups run

```sh
kubectl -n traffic-mlops get cronjobs
kubectl -n traffic-mlops get jobs --sort-by=.status.startTime
kubectl -n traffic-mlops create job --from=cronjob/postgres-backup pg-backup-manual
kubectl -n traffic-mlops logs job/pg-backup-manual -c dump
kubectl -n traffic-mlops logs job/pg-backup-manual -c upload
```

List the stored dumps from any pod with `mc`, or through a port-forward:

```sh
kubectl -n traffic-mlops port-forward svc/minio 9000:9000 &
mc alias set traffic http://localhost:9000 "$MINIO_ROOT_USER" "$MINIO_ROOT_PASSWORD"
mc ls traffic/backups/postgres/
```

A backup is only proven by a restore. Restore the latest dump into a scratch
database (step 3 below with `--dbname restore_check`) at least once a month.

## Restore PostgreSQL

Stop the writers first, so nothing writes while the data is replaced:

```sh
kubectl -n traffic-mlops scale deployment traffic-api mlflow airflow-webserver airflow-scheduler --replicas=0
# RKE2: also scale the role slots (api, api-next, train-tree, train-neural) to 0.
```

1. Download the dump you want (example: `20261217T023000Z`):

   ```sh
   mc cp --recursive traffic/backups/postgres/20261217T023000Z/ ./restore/
   ```

2. Copy it into the PostgreSQL pod:

   ```sh
   kubectl -n traffic-mlops cp ./restore postgres-0:/tmp/restore
   ```

3. Recreate and restore one database (repeat for `mlflow` and `airflow` if
   needed):

   ```sh
   kubectl -n traffic-mlops exec -it postgres-0 -- sh -c '
     dropdb -U traffic --if-exists traffic_management &&
     createdb -U traffic -O traffic traffic_management &&
     pg_restore -U traffic --dbname traffic_management --no-owner --role traffic \
       --exit-on-error /tmp/restore/traffic_management.dump'
   ```

   `globals.sql` contains the roles. It is only needed on a brand-new
   PostgreSQL volume whose roles differ: `psql -U traffic -d postgres -f /tmp/restore/globals.sql`
   (errors about roles that already exist are expected).

4. Remove the copy and start the writers again:

   ```sh
   kubectl -n traffic-mlops exec postgres-0 -- rm -rf /tmp/restore
   kubectl -n traffic-mlops scale deployment traffic-api mlflow airflow-webserver airflow-scheduler --replicas=1
   ```

   The API applies any newer Alembic migrations in its `migrate` init
   container, and MLflow runs `mlflow db upgrade` on start, so a dump taken
   before an upgrade can be restored into the upgraded release.

## Restore MinIO objects

From the in-cluster `backups` bucket nothing but dumps can be restored. For
dataset, model and MLflow artifact objects, copy them back from the off-site
target:

```sh
mc alias set offsite "$BACKUP_S3_ENDPOINT" "$BACKUP_S3_ACCESS_KEY" "$BACKUP_S3_SECRET_KEY"
mc mirror --overwrite offsite/traffic-mlops-backups/mlflow-artifacts traffic/mlflow-artifacts
# repeat per bucket: traffic-datasets, traffic-models, dvc-storage
```

Restore objects and the PostgreSQL dump from the same night so that database
rows (datasets, model versions, MLflow runs) and the objects they point to
match.
