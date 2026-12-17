# Phase 11 - Kubernetes Deployment

## Implemented

Kubernetes manifests are stored in:

```text
k8s/base
```

Resources included:

- Namespace: `traffic-mlops`
- ConfigMap: app config and PostgreSQL init script.
- Secret: generated from the overlay's git-ignored `secrets.env`.
- PostgreSQL StatefulSet + PVC.
- MinIO StatefulSet + PVC + bucket init Job.
- MLflow Deployment + Service.
- Airflow init Job, webserver Deployment, scheduler Deployment, DAG ConfigMap.
- Traffic API Deployment + PVC + NodePort Service.
- React web Deployment + NodePort Service.
- Optional Kubernetes smoke test Job.

## Secrets

No Secret is committed. Each overlay generates `traffic-secrets` with a
kustomize `secretGenerator` from a git-ignored `secrets.env`:

```powershell
Copy-Item k8s/overlays/local/secrets.env.example k8s/overlays/local/secrets.env
# replace every value in secrets.env (openssl rand -hex 32 for the keys/tokens)
```

Alternatively create the Secret yourself (for example with External Secrets
or Sealed Secrets) and apply `k8s/base` plus your own Secret; the workloads
only need a Secret named `traffic-secrets` with the keys listed in
`secrets.env.example`.

## Build Local Images

For Docker Desktop Kubernetes:

```powershell
docker build -t traffic-api:local -f infra/backend/Dockerfile .
docker build -t traffic-mlflow:local -f infra/mlflow/Dockerfile .
docker build -t traffic-web:local -f frontend/Dockerfile.prod ./frontend
```

For Minikube:

```powershell
minikube image build -t traffic-api:local -f infra/backend/Dockerfile .
minikube image build -t traffic-mlflow:local -f infra/mlflow/Dockerfile .
minikube image build -t traffic-web:local -f frontend/Dockerfile.prod ./frontend
```

## Deploy

```powershell
kubectl apply -k k8s/overlays/local
```

Wait for core services:

```powershell
kubectl -n traffic-mlops get pods -w
```

If `kubectl apply` fails with:

```text
failed to download openapi: the server could not find the requested resource
```

the current Kubernetes context/API server is broken or points to the wrong
target. This is not a Kustomize render error. Verify with:

```powershell
kubectl kustomize k8s/base
kubectl config current-context
kubectl cluster-info
kubectl version
```

For Docker Desktop Kubernetes, fix the context:

```powershell
kubectl config get-contexts
kubectl config use-context docker-desktop
kubectl cluster-info
```

If Docker Desktop Kubernetes is disabled, open Docker Desktop and enable:

```text
Settings -> Kubernetes -> Enable Kubernetes
```

Then restart Docker Desktop and retry:

```powershell
kubectl apply -k k8s/overlays/local
```

`--validate=false` only skips schema validation. It will not fix a broken API
server/context.

Run Airflow init again if needed:

```powershell
kubectl -n traffic-mlops delete job airflow-init
kubectl apply -f k8s/base/airflow.yaml
```

## Access Locally

API NodePort:

```text
http://localhost:30080/api/v1/health/live
```

Web NodePort:

```text
http://localhost:30073
```

For MLflow, Airflow and MinIO, prefer port-forward in local clusters:

```powershell
kubectl -n traffic-mlops port-forward svc/mlflow 5000:5000
kubectl -n traffic-mlops port-forward svc/airflow-webserver 8080:8080
kubectl -n traffic-mlops port-forward svc/minio 9001:9001
```

Then open:

```text
MLflow:  http://localhost:5000
Airflow: http://localhost:8080
MinIO:   http://localhost:9001
```

## Run Smoke Test In Kubernetes

The smoke test Job is optional, so it is not included in the default
Kustomization resources.

Apply it after the API is ready:

```powershell
kubectl apply -f k8s/base/smoke-test-job.yaml
kubectl -n traffic-mlops wait --for=condition=complete job/traffic-smoke-test --timeout=180s
kubectl -n traffic-mlops logs job/traffic-smoke-test
```

Clean up the Job:

```powershell
kubectl -n traffic-mlops delete job traffic-smoke-test
```

## Useful Checks

```powershell
kubectl -n traffic-mlops get all
kubectl -n traffic-mlops get pvc
kubectl -n traffic-mlops logs deploy/traffic-api
kubectl -n traffic-mlops logs deploy/airflow-scheduler
kubectl -n traffic-mlops logs deploy/mlflow
```

Check API readiness:

```powershell
Invoke-RestMethod http://localhost:30080/api/v1/health/ready
```

## Scaling Notes

- `traffic-api` is set to `replicas: 1` because model artifacts are stored on a
  local PVC path and prediction loads active model files from disk.
- To scale API horizontally, move model artifact serving fully to object storage
  or use a ReadWriteMany volume.
- PostgreSQL, MinIO and Airflow in this phase are local/demo manifests, not
  production HA deployments.
- Rate limiting from Phase 10 is in-memory per pod. For multiple API replicas,
  replace it with Redis or ingress/API-gateway rate limiting.

## Delete Local Deployment

```powershell
kubectl delete -k k8s/base
```

PVCs may remain depending on cluster reclaim policy. Delete manually for a clean
local reset:

```powershell
kubectl -n traffic-mlops delete pvc --all
```
