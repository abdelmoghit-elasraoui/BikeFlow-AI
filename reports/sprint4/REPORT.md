# Sprint 4 — cloud and industrialization

Completed 24 December 2026 on `main` (PR #31 and #32; Sprint 3 merged as #30).
Production remains **model `v5`** with Sprint 3 JWT auth enabled.

## 1. Packaging and CI/CD

- **Docker**:
  - `Dockerfile`: multi-stage build — Node 20 builds the React dashboard;
    Python 3.12 slim runtime installs the locked project via `uv`, includes
    `libgomp1` for LightGBM, copies the built dashboard, runs as non-root
    `bikeflow`, exposes port 8000 and has a `/health` healthcheck.
  - `docker-compose.yml`: `postgres` (18-alpine, healthcheck, `pgdata` volume),
    `api`, `collector`, `weather` loop, `prune` loop, `trainer` profile
    (`jobs`), optional `mlflow` and `airflow` (`mlops` profile). No secrets
    hardcoded; `.env.docker.example` documents required variables.
  - `docker/airflow.Dockerfile` + `dags/bikeflow_daily.py` (drift, prune,
    promotion note) for the optional Airflow profile.
  - **Verified**: `docker compose config --quiet` passes locally and in CI;
    GitHub Actions built the production image and ran
    `docker run --rm bikeflow-ai:ci bikeflow --help` successfully (run
    `51552989920`, compose job in 1m58s).
- **GitHub Actions** (restored and tracked after removing the old ignore rule):
  - `.github/workflows/checks.yml`: Python tests/lint/format, dashboard build,
    Compose validation, Docker image build + container smoke test.
  - `.github/workflows/deploy.yml`: on push to `main` / manual dispatch, builds
    dashboard, guards on repository secrets, runs `git fetch` + `git reset
    --hard origin/main` on the VPS, copies `dashboard/dist`, restarts collector
    and API, verifies `/health` and `/dashboard/`. Repository secrets
    `VPS_HOST`, `VPS_USER`, `VPS_PORT`, `VPS_SSH_KEY` are set through GitHub
    encrypted secrets (no key in Git). Deploy runs `51552140827` and
    `51553386256` completed successfully.
  - Existing `collect.yml` and `audit.yml` restored alongside.

## 2. Public deployment and security

- The VPS is behind provider NAT: TCP 80/443 is not forwarded, so Caddy could
  not complete Let's Encrypt HTTP-01; Caddy was disabled. Public HTTPS is
  provided by a **Cloudflare quick tunnel** systemd service
  (`ops/bikeflow-public.service`) forwarding to `127.0.0.1:8000`. Current URL
  at verification time (ephemeral, changes if cloudflared restarts):

  `https://ward-bargain-enabled-repeated.trycloudflare.com`

  Retrieve the current URL with:
  `ssh bikeflow 'journalctl -u bikeflow-public --no-pager | grep -oE "https://[a-z0-9-]+\.trycloudflare\.com" | tail -1'`.
- Public verification from outside the VPS: `/health` 200 with `auth_enabled:
  true`, `/dashboard/` 200 (login UI), `/stations` 401 without token. Public login
  verified through the tunnel: operator token 208 chars, `/auth/me` 200,
  `/queue` 200, `/predictions` 403 for operator (admin-only). Credentials are
  kept root-only at `/root/bikeflow-sprint3-credentials.txt` on the VPS (not in
  Git).
- For a permanent custom domain, configure a Cloudflare named tunnel or
  provider port-forward/reverse proxy with TLS; the quick tunnel is suitable
  for a course demo but changes URL on restart.
- **Active model and rollback**: `ops/bikeflow-api.service` reads
  `/srv/bikeflow/data/active_model` (default `v5`).
  `ops/activate-model.sh <version>` validates artifacts, atomically updates
  active/previous version files and restarts the API. Rollback drill executed
  on the VPS: activated `v4` (health `model_version: v4`), then
  `ops/activate-model.sh v5` restored production (health `model_version: v5`,
  `ACTIVE_MODEL=v5 PREVIOUS_MODEL=v4`).

## 3. Backups and restore drill

- `ops/backup.sh`: logs timestamped progress, dumps PostgreSQL (`pg_dump -Fc`)
  or SQLite, archives models, v2/v3 manifests and station spans, static/event
  data and reports, writes `SHA256SUMS`, and supports optional `rclone`/S3
  upload via `BIKEFLOW_BACKUP_REMOTE`. Raw GBFS snapshots are opt-in with
  `BIKEFLOW_BACKUP_RAW=1` because of size and need object-storage credentials.
- Installed `ops/bikeflow-backup.service` + `.timer` daily at 03:45 UTC on the
  VPS; ran it manually and copied archives off-host to the Mac `backups/`:
  - `backups/bikeflow-backup-20261224T091634Z/` (latest; PostgreSQL dump,
    `artifacts.tar.gz`, `SHA256SUMS`) — checksums OK.
  - First archive `backups/bikeflow-backup-20261224T090507Z/` was restored
    into a temporary PostgreSQL database on the VPS (`pg_restore`), verified
    rows: 79,715 polls, 17,332 predictions, then the temporary DB was dropped.
- Remaining gap: raw snapshots (14GB) are not yet copied off-host; the script
  supports it when an object-storage remote/disk is available.

## 4. Monitoring, experiments, promotion gate and rollback

- `bikeflow drift-check` + `ops/bikeflow-drift.service/.timer` daily at 04:05
  UTC. Latest VPS result: **status ok** — poll freshness 37.4s, station-count
  change −0.08%, stale stations 2.44%, invalid 0%, live weather archive age
  1,166s (all within thresholds). Result written to
  `/srv/bikeflow/data/drift_latest.json` and an `evaluations` row.
- `bikeflow log-experiment --version <v>` writes `reports/experiments/<v>.json`
  with dataset hash, feature groups, params, calibration, metrics and SHA-256
  artifact hashes; optional MLflow logging when `BIKEFLOW_MLFLOW_TRACKING_URI`
  is set. v5/v4 records created and persisted to PostgreSQL evaluations.
- `bikeflow promotion-gate` compares candidate vs active on identical recent
  chronological rows (`data/processed/v3`, 18 Nov–1 Dec 2026: 1,392,768
  30-min and 696,384 60-min rows) using overall MAE improvement, per-slice
  regression cap, busy50 regression cap and finite/valid output checks:
  - **Accepted**: candidate `v5` vs active `v1` — mean improvement **+21.49%**,
    worst slice +16.80%, worst busy50 +29.73%, all checks true
    (`reports/sprint4/promotion_v5_vs_v1_accepted.json`).
  - **Rejected**: candidate `v4` vs active `v5` with required improvement
    ≥ 0.5% — mean improvement only **+0.04%**, checks
    `overall_improvement=false` (`reports/sprint4/promotion_v4_vs_v5_rejected.json`).
  - Evaluation slices and reports: `eval_v1_window.json`,
    `eval_v4_window.json`, `eval_v5_window.json`. All four promotion/experiment
    records were stored in the VPS `evaluations` table.
- Rollback demonstrated with the active-model script as described in §2.

## 5. Optional heavy services and unfinished items

- MLflow and Airflow profile services and DAG are packaged and config-validated
  but were not started on the 3GB VPS (optional `mlops` profile; lightweight
  local registry/evaluations used instead).
- Full 1200-tree `v6` training was started locally but cancelled after the
  first flow remained in training well beyond the quick tuning runs (expected
  multi-hour CPU run); partial artifacts were removed, so no unvalidated `v6`
  was promoted. The Compose `trainer` service and Airflow DAG are the
  scheduled path; `v5` remains deployed.
- Live-state correction remains staged/disabled pending December labels.
- Quick-tunnel URL is ephemeral; raw-snapshot off-host backup awaits object
  storage credentials; local Docker daemon was unavailable, so Docker build
  verification was done in GitHub Actions.

## 6. Verification summary

- Python tests: **102 passed, 7 skipped** (skips are Postgres-env store tests);
  `ruff check src tests` and `ruff format --check src tests` pass.
- GitHub Actions Checks: Python, dashboard, compose + Docker image build all
  passed (run `51552989920` for PR #32; push-main Checks run `51552140849`).
- Deploy workflow: runs `51552140827` and `51553386256` passed.
- Public URL verified: health/dashboard 200, protected route 401 without token.
- Production VPS services active: `bikeflow-collector`, `bikeflow-api`,
  `postgresql`, `bikeflow-public`, weather/prune/backup/drift timers;
  `caddy` disabled (NAT blocks 80/443).
- Exact commands: `reports/sprint4/VERIFICATION.txt`.
