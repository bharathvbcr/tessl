# Ephemeral Cloud GPU Runners (`tessl`)

The `gpu` suite in `.github/workflows/ci.yml` executes on single-use ephemeral bare-metal Apple Silicon runners (such as MacStadium Orka or dedicated cloud Mac hosts exposing Metal 4 command queues and M5-class TensorOps). The `bench` job remains on dedicated bare-metal (`HAS_METAL_RUNNER`) because throughput benchmarking is out of scope for ephemeral shared cloud hosts.

## Lifecycle and Isolation

- **Single-use ephemeral runners:** `provision-metal-gpu` provisions a fresh single-use (`ephemeral: true`) Apple Silicon host per run and passes its dynamic `runner_label` to `gpu`.
- **Guaranteed teardown:** `teardown-metal-gpu` runs with `if: always()` to terminate `instance_id` immediately after `gpu` finishes, fails, cancels, or times out. Provisioning requests also specify `max_lifetime_minutes: 105` as a cloud-enforced hard TTL.
- **Trigger and fork PR gating:** Ephemeral GPU jobs run only on:
  - Pushes to `main`
  - Nightly schedule (`0 6 * * *` UTC)
  - Manual `workflow_dispatch`
  - Same-repository pull requests (`github.event.pull_request.head.repo.full_name == github.repository`) carrying the maintainer-applied `run-gpu` label
  - Untrusted fork pull requests cannot reach cloud GPU provisioning or runners even if `run-gpu` is present or the workflow file is edited: `provision-metal-gpu` is bound to the protected `gpu-runners` GitHub Environment (configured with required reviewers and branch protection), and `teardown-metal-gpu` runs without manual environment approval when `instance_id != ''` on authorized runs so cleanup is never blocked. To run GPU tests on an external fork PR, push the reviewed commit to a same-repository branch or trigger `workflow_dispatch` after review.

## OIDC Authentication (Zero Static Cloud Secrets)

No long-lived cloud credentials or API keys are stored in repository secrets.

- `provision-metal-gpu` and `teardown-metal-gpu` run on `ubuntu-latest` with `permissions: { contents: read, id-token: write }` and mint short-lived GitHub OIDC tokens scoped to `vars.CLOUD_OIDC_AUDIENCE` (default `ojas-ci-gpu-runners`).
- Restrict the cloud OIDC trust policy `sub` claim for provisioning to the protected environment (`repo:bharathvbcr/tessl:environment:gpu-runners`) so tokens minted outside `gpu-runners` cannot allocate cloud GPU hosts even if a fork modifies the workflow. Scope teardown DELETE authorization strictly to existing `instance_id`s for `bharathvbcr/tessl` (or bind teardown to a dedicated delete-only role) so `if: always()` cleanup completes without waiting for manual approval.
- `gpu` executes with `permissions: { contents: read }` only (no `id-token: write`).

## Repository Variables

Configure under **Settings -> Secrets and variables -> Actions -> Variables**:

| Variable | Purpose |
| --- | --- |
| `EPHEMERAL_METAL_RUNNER_ENABLED` | Set to `true` to enable ephemeral Apple Silicon Metal 4 runs. |
| `METAL_CLOUD_PROVISION_URL` | Optional OIDC-authenticated provisioner endpoint for ephemeral bare-metal Apple Silicon hosts (e.g. Orka/cloud Mac controller). |
| `METAL_GPU_RUNNER` | Optional autoscaled ephemeral Apple Silicon runner label if using a runner scale set instead of `METAL_CLOUD_PROVISION_URL`. |
| `CLOUD_OIDC_AUDIENCE` | Optional OIDC JWT audience (defaults to `ojas-ci-gpu-runners`). |
| `GPU_MONTHLY_SPEND_CAP_USD` | Monthly spend ceiling forwarded in provisioning metadata and enforced by cloud billing alarms (defaults to `300`). |

## Timeouts and Cost Controls

- `provision-metal-gpu`: `10` minutes
- `gpu`: `90` minutes
- `teardown-metal-gpu`: `10` minutes
- Configure cloud billing budget alerts at 50%, 80%, and 100% of `GPU_MONTHLY_SPEND_CAP_USD` with automatic provisioning cutoff at 100%.
