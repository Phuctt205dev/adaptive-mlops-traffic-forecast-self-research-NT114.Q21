# Deploy runner for a Linux machine; built and started by scripts/cicd/linux_runner.py.
FROM ghcr.io/actions/actions-runner:2.339.1@sha256:f27b6b17cac3d21c17d5c04f785d5230fae2f5d728c1aecb2038bbcf2ad3eae7
ARG KUBECTL_VERSION
ARG KUBECTL_SHA256
USER root
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 \
 && rm -rf /var/lib/apt/lists/* \
 && ln -s /usr/bin/python3 /usr/local/bin/python \
 && curl -fsSL --retry 3 -o /usr/local/bin/kubectl "https://dl.k8s.io/release/${KUBECTL_VERSION}/bin/linux/amd64/kubectl" \
 && echo "${KUBECTL_SHA256}  /usr/local/bin/kubectl" | sha256sum -c - \
 && chmod 0755 /usr/local/bin/kubectl \
 && install -d -o runner -g runner -m 0700 /run/traffic-delivery
COPY job_guard.sh /usr/local/bin/job_guard.sh
ENV ACTIONS_RUNNER_HOOK_JOB_STARTED=/usr/local/bin/job_guard.sh \
    TRAFFIC_KUBECONFIG=/run/traffic-delivery/kubeconfig.json
USER runner
CMD ["./run.sh"]
