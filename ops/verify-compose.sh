#!/usr/bin/env bash
# Full-stack Compose verification for BikeFlow: postgres, api, collector,
# weather, prune, MLflow, Airflow and the trainer profile smoke.
# Usage: COMPOSE_ENV_FILE=.env.docker ops/verify-compose.sh [--keep]
# The env file needs POSTGRES_PASSWORD, BIKEFLOW_JWT_SECRET and BIKEFLOW_USERS_JSON.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
ENV_FILE="${COMPOSE_ENV_FILE:-.env.docker}"
if [ ! -f "$ENV_FILE" ]; then
  echo "Compose env file not found: $ENV_FILE (set COMPOSE_ENV_FILE)" >&2
  exit 1
fi
KEEP=0
if [ "${1:-}" = "--keep" ]; then KEEP=1; fi
STARTED=$(date +%s)
log() {
  printf '[%s UTC +%7.1fs] %s\n' "$(date -u +%H:%M:%S)" "$(($(date +%s) - STARTED))" "$*"
}
COMPOSE=(docker compose --env-file "$ENV_FILE" -f docker-compose.yml)

cleanup() {
  if [ "$KEEP" -eq 0 ]; then
    log "Stopping Compose stack and volumes"
    "${COMPOSE[@]}" --profile mlops --profile jobs down -v --remove-orphans >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

wait_http() {
  local name="$1" url="$2" seconds="${3:-120}"
  local deadline=$(( $(date +%s) + seconds ))
  while [ "$(date +%s)" -lt "$deadline" ]; do
    if curl -fsS --max-time 5 "$url" >/tmp/bikeflow-compose-wait.out 2>/dev/null; then
      log "$name ready: $url"
      return 0
    fi
    sleep 2
  done
  log "Timed out waiting for $name: $url"
  curl -sS --max-time 5 "$url" || true
  return 1
}

log "Validating compose configuration"
"${COMPOSE[@]}" --profile mlops --profile jobs config --quiet
log "Building shared API image and Airflow image"
"${COMPOSE[@]}" --profile mlops --profile jobs build api airflow
log "Starting full stack (postgres, api, collector, weather, prune, mlflow, airflow)"
"${COMPOSE[@]}" --profile mlops up -d --no-build postgres api collector weather prune mlflow airflow
wait_http "API health" "http://127.0.0.1:8000/health" 180
curl -fsS -o /dev/null -w 'dashboard_http=%{http_code}\n' http://127.0.0.1:8000/dashboard/
curl -fsS "http://127.0.0.1:8000/health" | tee /tmp/bikeflow-compose-health.json
echo
wait_http "MLflow" "http://127.0.0.1:5000/api/2.0/mlflow/experiments/search?max_results=10" 120
wait_http "Airflow" "http://127.0.0.1:8080/health" 240
log "Compose service state"
"${COMPOSE[@]}" --profile mlops ps
log "Logging v5 experiment to MLflow through the API container"
"${COMPOSE[@]}" exec -T api bikeflow log-experiment --version v5 --models /app/data/models --out-dir /tmp/mlflow-smoke --mlflow-uri http://mlflow:5000
python3 - <<'PY'
import json, urllib.request
base = "http://127.0.0.1:5000/api/2.0/mlflow"
req = urllib.request.Request(
    f"{base}/experiments/get-by-name?experiment_name=bikeflow",
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=10) as response:
    exp = json.load(response)
print("mlflow_experiment_id=" + str(exp["experiment"]["experiment_id"]))
PY
log "Running trainer profile smoke (mlops-cycle, no new labels expected)"
"${COMPOSE[@]}" --profile jobs run --rm --no-deps trainer
log "Listing Airflow DAGs and executing mlops DAG tasks"
"${COMPOSE[@]}" exec -T airflow airflow dags list
"${COMPOSE[@]}" exec -T airflow airflow tasks test bikeflow_mlops mlops_evaluate_outcomes 2026-12-30
"${COMPOSE[@]}" exec -T airflow airflow tasks test bikeflow_mlops mlops_retrain_and_promotion_gate 2026-12-30
log "Full-stack Compose verification passed"
