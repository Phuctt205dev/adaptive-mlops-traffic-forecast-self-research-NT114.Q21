# syntax=docker/dockerfile:1.7
# API / drift-worker image for docker-compose and the EKS overlay.
# The root Dockerfile is a byte-identical copy (tests enforce it).
#
# - Dependencies: requirements/backend-cpu.txt, pinned by
#   requirements/roles/constraints.txt; CPU wheels only.
# - Base: the same digest-pinned python image as the RKE2 role images
#   (deployment/rke2/role-baseline.json).
# - Runs as uid 10001; the code under /app is root-owned and read-only.
ARG PYTHON_IMAGE=docker.io/library/python:3.11-slim-bookworm@sha256:e8c69d86735f6df3efa06b324694fe51f0422785f83a3bd463052636c2421944

FROM ${PYTHON_IMAGE} AS deps
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1
RUN python -m venv /opt/venv
COPY requirements/backend-cpu.txt /tmp/requirements/backend-cpu.txt
COPY requirements/roles/ /tmp/requirements/roles/
RUN --mount=type=cache,target=/root/.cache/pip \
    /opt/venv/bin/pip install -r /tmp/requirements/backend-cpu.txt

FROM ${PYTHON_IMAGE}
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PATH=/opt/venv/bin:$PATH \
    HOME=/tmp \
    MPLCONFIGDIR=/tmp/matplotlib
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 app \
    && useradd --uid 10001 --gid 10001 --no-create-home --home-dir /tmp app
COPY --from=deps /opt/venv /opt/venv
WORKDIR /app
COPY . .
USER 10001:10001

EXPOSE 8000
# One worker on purpose: models and rate limits live in process memory.
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
