# Ubuntu host runbook

The collector and API run on a Sydney Ubuntu 26.04 VPS (2 vCPU, 3GB RAM,
20GB NVMe + 100GB HDD). Replaces the earlier London host, which replaced the
Windows host. Chosen for cost: only three months of semester remain and the
measured load is small.

## Layout

```
/srv/bikeflow/            code, venv, SQLite, models
/srv/bikeflow/data/raw/gbfs -> /data/bikeflow_raw/gbfs   (symlink)
/data/bikeflow_raw/gbfs/  live raw snapshots (100GB disk)
/data/gbfs/               pre-merge archive, 16 Oct-12 Nov (3.8GB, kept)
/data/sidace_harvester/   separate harvested document set
```

The database stays on the NVMe (`/srv/bikeflow/data/observations.sqlite`);
raw snapshots go to the HDD. The HDD is mounted by UUID in `/etc/fstab`:

```
/dev/vdb /data ext4 defaults,noatime 0 2
```

## Disk move (16 December 2026)

The collector had been writing the raw archive to `/srv` (the 19 GB root disk),
which reached 93% with 1.5 GB free, about five days of growth. The archive
(68,249 files, 14 GB) was copied to `/data/bikeflow_raw/gbfs`, verified by file
count, total bytes and a full checksum comparison, and the old path was
replaced by a symlink. All 68,249 files were preserved; nothing was deleted.
Root is back to 20% used. The pre-merge `/data/gbfs` copy was left untouched.

## Services

Both run as the `bikeflow` system user and start at boot.

```bash
systemctl status bikeflow-collector --no-pager
systemctl status bikeflow-api --no-pager
journalctl -u bikeflow-collector -n 20 --no-pager
journalctl -u bikeflow-api -n 20 --no-pager
```

- `bikeflow-collector.service` runs `collect --count 0 --interval 60`.
- `bikeflow-api.service` runs `serve --version v5 --host 127.0.0.1 --port 8000`.

Both `Restart=always` with a 10s delay.

## Weather archive

Hourly forecasts are archived every 30 minutes so serving never calls an
external API. The unit files are `ops/bikeflow-weather.service` and
`ops/bikeflow-weather.timer`.

```bash
cp ops/bikeflow-weather.* /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now bikeflow-weather.timer
systemctl list-timers bikeflow-weather.timer --no-pager
journalctl -u bikeflow-weather -n 10 --no-pager
ls -lh /srv/bikeflow/data/weather/live_forecast.parquet
```

The API reads `data/weather/live_forecast.parquet` when the served model lists
weather columns in `metadata.json`; if the file is missing, the weather columns
stay empty and LightGBM handles the missing values.

## Why the venv is special

`uv` installed Python under `/root/.local/share/uv/python`, which the service
user cannot read. The Python tree was copied to `/opt/uv-python` and the venv
recreated with:

```bash
uv venv --python /opt/uv-python/cpython-3.12.16-linux-x86_64-gnu/bin/python3.12
uv sync --locked
```

System Python is 3.14, outside the project's `>=3.12,<3.14` range.

`libgomp1` is required by LightGBM: `apt install -y libgomp1`.

## Access from the Mac

`~/.ssh/config`:

```
Host bikeflow
  HostName 139.99.145.71
  Port 3137
  User root
```

Tunnel and check:

```bash
ssh -f -N -L 8000:127.0.0.1:8000 bikeflow
curl -s localhost:8000/freshness | python3 -m json.tool
```

## Retention

No automatic deletion. All raw snapshots are kept so the history is complete for
later model evaluation and retraining.

Growth is about 300MB per day (~9GB per month), against 67GB free on the
100GB disk after the 16 December move. Three months of collection needs roughly 27GB, leaving room for the
9.2GB `sidace_harvester` set and snapshots. Watch `df -h /data` monthly.

## Migration notes (12 November 2026, London → Sydney)

- New host: 2 vCPU, 3GB RAM, 20GB root + 100GB data disk (98GB usable).
- Data copied server-to-server with rsync using a dedicated key generated on the
  new host: raw snapshots (19,399 files, 3.8GB), `sidace_harvester` (9.2GB),
  SQLite DB, models, and processed targets.
- Services were installed with the same systemd units and started after the
  copy; the old London services were stopped and disabled.
- No data loss: the poll history is continuous (gap only for the minutes during
  the switch).
- Mac SSH alias `bikeflow` now points to the Sydney host (port 3137); the London
  host is `bikeflow-old` for rollback.

## Migration notes (4 November 2026, Windows → London)

- Raw snapshots (8,135 files, 1.6GB) were moved day by day; checksum-free but
  file counts match the source.
- The SQLite `observations` table was **not** migrated: it was 11.2GB because it
  repeats each station's JSON payload per poll. `polls` (8,023), `errors` (124),
  and `predictions` (14,689) were exported to CSV and imported into a fresh DB.
  The table has since been removed from the collector entirely; the API reads
  station state from the newest raw snapshot. The database is 18MB for the same
  history. See `docs/PROJECT_GUIDE.md` section 3.6.
- Historical observations remain available in the raw archive; the database
  restarts from 4 November.
- Collection was down from 24 October (Windows disk full) to 4 November. The
  outage is visible in `coverage` as `max_gap_seconds` (~967,550s) and in the
  `errors` table (`No space left on device`).

## PostgreSQL (Sprint 2)

`BIKEFLOW_DATABASE_URL` in `/etc/bikeflow.env` selects the backend; without it
the services fall back to the SQLite file in the data directory. The store
interface, schema and queries are identical on both.

```bash
apt-get update && apt-get install -y postgresql
su - postgres -c "psql -c \"CREATE ROLE bikeflow LOGIN PASSWORD '<generated>';\""
su - postgres -c "psql -c \"CREATE DATABASE bikeflow OWNER bikeflow;\""
cat > /etc/bikeflow.env <<'EOT'
BIKEFLOW_DATABASE_URL=postgresql://bikeflow:<generated>@127.0.0.1:5432/bikeflow
BIKEFLOW_PREDICTIONS_RETENTION_DAYS=30
EOT
chmod 600 /etc/bikeflow.env
```

Migrate the existing log once (the collector and API can keep running; poll
inserts are idempotent and predictions upsert on the dedup key):

```bash
cd /srv/bikeflow
.venv/bin/bikeflow migrate-store --sqlite data/observations.sqlite --to "$BIKEFLOW_DATABASE_URL"
```

Install the units from `ops/` (they load `/etc/bikeflow.env`), run one prune
and verify both services read from PostgreSQL:

```bash
cp ops/bikeflow-collector.service ops/bikeflow-api.service /etc/systemd/system/
cp ops/bikeflow-prune.service ops/bikeflow-prune.timer /etc/systemd/system/
systemctl daemon-reload
systemctl restart bikeflow-collector bikeflow-api
systemctl enable --now bikeflow-prune.timer
systemctl status bikeflow-prune.timer --no-pager
journalctl -u bikeflow-api -n 5 --no-pager
```

Retention: predictions older than 30 days are deleted by the daily timer and at
API startup. Raw snapshots, polls, errors and evaluation records are kept.

## Dashboard

The built frontend is static files in `dashboard/dist`, served by the API at
`/dashboard/`. Build on the Mac and copy the bundle:

```bash
cd dashboard && npm ci && npm run build
rsync -az --delete dashboard/dist/ bikeflow:/srv/bikeflow/dashboard/dist/
```

`bikeflow-api` mounts `dashboard/dist` relative to `/srv/bikeflow` (or
`BIKEFLOW_DASHBOARD_DIR`). Verify with `curl -s localhost:8000/dashboard/`; `/`
redirects there. The dashboard calls `/map`, `/stations/...` and `/replay` on
the same origin.

## Retention and storage

- `bikeflow-prune.service` / `.timer` runs `bikeflow prune-predictions` daily at
  04:15; the API also prunes at startup. Predictions older than 30 days
  (`BIKEFLOW_PREDICTIONS_RETENTION_DAYS`) are deleted; raw snapshots and poll
  metadata are kept.
- Bulk endpoints (`/map`, `/queue`) log predictions once per target window and
  horizon; later calls in the same window do not add rows.


## Sprint 3 API security (JWT, roles, rate limits)

The API supports JWT login with `operator` and `admin` roles and fails closed
when authentication is required (the default) but the secret or users file is
missing, too short, or readable by other users. Generate a signing secret and
hash the passwords interactively on the host:

```bash
cd /srv/bikeflow
.venv/bin/bikeflow generate-secret
.venv/bin/bikeflow hash-password          # paste hash into password_hash below
.venv/bin/bikeflow hash-password
```

Create `/etc/bikeflow-users.json` (mode 600) with only password hashes:

```json
[
  {"username": "operator", "role": "operator", "password_hash": "pbkdf2_sha256$..."},
  {"username": "admin", "role": "admin", "password_hash": "pbkdf2_sha256$..."}
]
```

Append to `/etc/bikeflow.env` (mode 600):

```bash
BIKEFLOW_AUTH_REQUIRED=1
BIKEFLOW_JWT_SECRET=<output of generate-secret>
BIKEFLOW_USERS_FILE=/etc/bikeflow-users.json
BIKEFLOW_JWT_TTL_SECONDS=3600
BIKEFLOW_RATE_LIMIT_PER_MINUTE=120
BIKEFLOW_AUTH_RATE_LIMIT_PER_MINUTE=10
```

```bash
chown bikeflow:bikeflow /etc/bikeflow-users.json
chmod 600 /etc/bikeflow-users.json /etc/bikeflow.env
systemctl restart bikeflow-api
curl -s localhost:8000/health | python3 -m json.tool   # auth_enabled: true
TOKEN=$(curl -s -X POST localhost:8000/auth/token -H 'Content-Type: application/json'   -d '{"username":"operator","password":"<operator password>"}' | python3 -c 'import sys,json; print(json.load(sys.stdin)["access_token"])')
curl -s -H "Authorization: Bearer $TOKEN" 'localhost:8000/queue?horizon=30&limit=5' | python3 -m json.tool
```

Protected routes: `operator` or `admin` can access `/stations`, `/forecasts/*`,
`/queue`, `/map`, `/replay/*`, `/stations/*/history`, `/auth/me`; `admin` also
accesses `/predictions` and `/admin/summary`. `/health`, `/freshness`,
`/auth/token`, `/docs` and the static dashboard login page are public. The
dashboard shows a login screen and stores the short-lived bearer token in the
browser; sign out clears it.

Rate limits are in-memory per API process (the systemd unit runs one uvicorn
worker); `/auth/token` has its own stricter bucket. `BIKEFLOW_AUTH_REQUIRED=0`
is intended only for local tests/development and must not be used on the VPS.

## Sprint 4 deployment, public access and operations (24 December 2026)

### Public HTTPS access

The host is behind provider NAT: inbound TCP 80/443 is not forwarded, so
Caddy/Let's Encrypt HTTP-01 cannot obtain a certificate (it was installed for a
test and disabled). Public access uses a Cloudflare quick tunnel, which needs no
inbound port or account and terminates HTTPS at Cloudflare:

```bash
cp ops/bikeflow-public.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now bikeflow-public.service
systemctl is-active bikeflow-public.service
# Read the current URL (changes if cloudflared restarts):
journalctl -u bikeflow-public --no-pager | grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' | tail -1
```

The tunnel forwards to `http://127.0.0.1:8000` where `bikeflow-api` binds.
Authentication remains enforced (`BIKEFLOW_AUTH_REQUIRED=1`), so the public
dashboard shows the login screen and protected API routes return 401 without a
token. For a permanent custom domain, replace the quick tunnel with a
Cloudflare named tunnel or a provider port-forward/reverse proxy with TLS.

### Active model activation and rollback

`ops/bikeflow-api.service` reads `/srv/bikeflow/data/active_model` (default
`v5` when absent). Validate and switch atomically with:

```bash
sudo /srv/bikeflow/ops/activate-model.sh v6
# health/version check; previous version is recorded in data/previous_model
sudo /srv/bikeflow/ops/activate-model.sh v5   # rollback
```

`v8` keeps the `v5` flow artifacts and adds the calibrated failure-risk bundle
(`failure_metadata.json`, six 30/60-minute empty/full/any LightGBM classifiers and
the 4-hour outage severity model). The activation script validates both layers
before switching. On the VPS, the raw archive is large, so multi-week failure
evaluation uses bounded-memory daily chunks with a 125-minute history warmup:

```bash
PYTHONPATH=/srv/bikeflow/src /srv/bikeflow/.venv/bin/bikeflow --data-dir /srv/bikeflow/data \
  failure-eval --models /srv/bikeflow/data/models --version v8 \
  --start "2026-11-12 00:00" --end "2026-11-26 00:00" \
  --issue-step 15 --weather-cache /srv/bikeflow/data/raw/weather_ext \
  --chunk-days 1 --lookback-minutes 125 \
  --out /srv/bikeflow/reports/v8/failure_eval_nov12_nov25.json

/srv/bikeflow/.venv/bin/bikeflow failure-gate \
  --report-file /srv/bikeflow/reports/v8/failure_eval_nov12_nov25.json \
  --out /srv/bikeflow/reports/v8/failure_gate.json

sudo /srv/bikeflow/ops/activate-model.sh v8
# health exposes model_version=v8 and failure_model_loaded=true
sudo /srv/bikeflow/ops/activate-model.sh v5   # rollback
```

The default failure gate requires at least 14 evaluation day slices, top-20
`new_any` precision ≥ 0.40, at least +5 percentage points over closest-to-boundary,
and absolute calibration bias ≤ 0.03 at both 30 and 60 minutes. The API keeps the
flow queue split into working stations (`about_to_fail`) and a separate
`already_failed` bucket; `/health` reports `failure_model_loaded`.

### Backups

`ops/backup.sh` dumps PostgreSQL (or copies SQLite), archives models, manifests,
static/event data and reports, writes `SHA256SUMS`, and optionally uploads via
`rclone`/`aws s3` when `BIKEFLOW_BACKUP_REMOTE` is set. Raw GBFS snapshots are
several GB and are opt-in with `BIKEFLOW_BACKUP_RAW=1`; configure an object
storage remote for off-host raw copies. Timers:

```bash
cp ops/bikeflow-backup.service ops/bikeflow-backup.timer /etc/systemd/system/
systemctl daemon-reload && systemctl enable --now bikeflow-backup.timer
systemctl start bikeflow-backup.service
ls -lh /srv/bikeflow-backups/
```

Off-host copy example: `scp -qr bikeflow:/srv/bikeflow-backups/<dir> backups/`
and verify `sha256sum -c SHA256SUMS`. A backup was restored into a temporary
PostgreSQL database to verify row counts.

### Drift checks

```bash
cp ops/bikeflow-drift.service ops/bikeflow-drift.timer /etc/systemd/system/
systemctl daemon-reload && systemctl enable --now bikeflow-drift.timer
systemctl start bikeflow-drift.service
cat /srv/bikeflow/data/drift_latest.json
```

Checks poll freshness, station-count drop, stale/invalid station percentage and
live weather archive freshness; each result is stored as an `evaluations` row.

### CI/CD and Docker

`.github/workflows/checks.yml` runs Python tests/lint, dashboard build and
`docker compose config`; `.github/workflows/deploy.yml` builds the dashboard,
runs `git fetch/reset --hard origin/main` on the VPS, copies the built dist,
restarts services and verifies `/health`/`/dashboard/` using repository secrets
`VPS_HOST`, `VPS_USER`, `VPS_PORT`, `VPS_SSH_KEY`. `Dockerfile` builds the
frontend and Python runtime; `docker-compose.yml` defines postgres, api,
collector, weather, prune, trainer (profile `jobs`), and optional MLflow/Airflow
(profile `mlops`, Airflow image built from `docker/airflow.Dockerfile`).

## MLOps loop, MLflow and Compose profiles

### Production systemd schedule (lightweight)

Production remains on systemd rather than the heavy Compose/Airflow/MLflow
profiles: the VPS has 2 vCPU / 3 GB RAM, so full LightGBM candidate training
and Airflow/MLflow would risk memory pressure and compete with the live API and
collector. The lightweight VPS job runs label checks, target extension,
outcome evaluation and the retrain trigger:

```bash
cp ops/bikeflow-mlops.service ops/bikeflow-mlops.timer /etc/systemd/system/
systemctl daemon-reload && systemctl enable --now bikeflow-mlops.timer
systemctl start bikeflow-mlops.service
cat /srv/bikeflow/data/mlops/state.json
```

Prerequisites on the VPS: the latest processed targets (currently
`/srv/bikeflow/data/processed/v3`), weather cache
`/srv/bikeflow/data/raw/weather_ext`, station mapping
`/srv/bikeflow/reports/first-session/station_mapping.csv`, models and
`/srv/bikeflow/data/active_model`. Outputs go under
`/srv/bikeflow/data/mlops/` (state, evaluation JSON reports) and the
PostgreSQL `evaluations` table.

`bikeflow mlops-cycle --evaluate-only` runs daily at 05:30 UTC after the drift
timer. It checks S3 for the next monthly `YYYYMM-citibike-tripdata.zip`; when
available it downloads it, extends targets to the next `vN`, fetches needed
weather months, evaluates the active model on the new labels, matches stored
predictions to new trip labels, and records `fresh_labels`,
`drift_status`, `monitoring_warrants_retrain` and `retrain_required` in state.
When no new labels exist it is a cheap no-op apart from the S3 HEAD check.

### Retraining trigger and promotion gate

Candidate training and promotion-gate execution run on a host with enough RAM
using the same CLI: `bikeflow mlops-cycle --skip-evaluate` reads the state and
only trains when `retrain_required` is true (fresh labels or a drift alert).
It trains the validated `no_holiday_tuned` recipe with calibrated Poisson,
writes an experiment record, runs the identical-row forecast gate (and optional
risk gate files), and only activates the model if `--activate-if-accepted` is
explicitly passed. Drift alone never bypasses the promotion gate.

The Compose `trainer` profile (`--profile jobs`) runs this command, and the
`bikeflow_mlops` Airflow DAG (`--profile mlops`) runs the evaluation task then
the conditional retrain/promotion-gate task daily. Verify the full stack
locally with a populated `data/` tree and a `.env.docker` file:

```bash
COMPOSE_ENV_FILE=.env.docker ops/verify-compose.sh
```

It validates Compose, builds the API and Airflow images, starts postgres, API,
collector, weather, prune, MLflow and Airflow, checks health/dashboard/MLflow/
Airflow endpoints, logs an MLflow experiment through the API container, runs
the trainer profile smoke and executes the MLOps Airflow tasks.

### MLflow and accepted lightweight registry

The primary production experiment registry is the versioned JSON files in
`reports/experiments/<version>.json` plus PostgreSQL/SQLite `evaluations` rows
(this is the **accepted lightweight implementation** for the 3 GB VPS). The
Compose `mlflow` profile adds optional real MLflow tracking:
`bikeflow log-experiment --version v5 --mlflow-uri http://127.0.0.1:5000`
(inside Compose use `http://mlflow:5000`) logs params, metrics, tags and
artifact SHA-256 tags via MLflow's REST API without requiring the MLflow Python
client. The REST logger was verified end-to-end against the Compose MLflow
server.
