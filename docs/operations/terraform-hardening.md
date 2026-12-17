# Opt-in Terraform hardening (infra/aws/terraform)

Two settings are available but **off by default**, so `terraform plan` on the
existing stack shows no change until you opt in.

## Immutable ECR tags: `ecr_image_tag_mutability = "IMMUTABLE"`

- Effect: a tag, once pushed, can never point to different content. Rollbacks
  and audits then always mean the same image.
- Terraform impact: in-place update of the four `aws_ecr_repository`
  resources. Nothing is recreated and existing images stay.
- Before switching:
  - push with `scripts/deploy/build_and_push_ecr.ps1` (it now tags with the git
    commit by default) and do **not** pass `-PushLatest`;
  - render with `scripts/deploy/render_eks_manifests.ps1`, which writes the same
    commit tag into the manifests (placeholder `git-sha` in
    `k8s/overlays/eks/kustomization.yaml`);
  - an old tag such as `v1` that already exists cannot be pushed again: use a
    new tag.

## Private worker nodes: `enable_private_nodes = true`

- Effect: the managed node group moves from the public subnets (public IPs on
  every node) to new private subnets that reach the internet through one NAT
  gateway. Load balancers stay in the public subnets.
- Terraform impact:
  - creates 2 private subnets (`cidrsubnet(vpc_cidr, 8, 10..)`), one Elastic IP,
    one NAT gateway, a route table and associations;
  - **replaces `aws_eks_node_group.default`** (`subnet_ids` cannot change in
    place): new nodes are created, pods are rescheduled, the EBS volumes of
    PostgreSQL/MinIO detach and re-attach (a few minutes of downtime, data is
    kept). EBS volumes are zonal: keep both subnets in the same AZs as before
    (the default picks the same first two AZs);
  - adds the NAT gateway hourly and per-GB cost.
- The EKS control plane subnets are not changed.
- Run `terraform plan` first and check that only the resources above change.

Example `terraform.tfvars`:

```hcl
ecr_image_tag_mutability = "IMMUTABLE"
enable_private_nodes     = true
```
