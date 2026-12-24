#!/usr/bin/env bash
# Off-host-ready backup: PostgreSQL/SQLite metadata, models, manifests and reports.
# Logs timestamped progress; raw snapshots are opt-in (BIKEFLOW_BACKUP_RAW=1) because
# they are several GB. Set BIKEFLOW_BACKUP_REMOTE to an rclone destination (e.g.
# "s3:bikeflow-backups") to push the archive after creation.
set -euo pipefail

log() { printf '[%s UTC] Backup: %s\n' "$(date -u +%H:%M:%S)" "$*"; }

REPO="${BIKEFLOW_REPO:-/srv/bikeflow}"
OUT_DIR="${BIKEFLOW_BACKUP_DIR:-/srv/bikeflow-backups}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
ARCHIVE="$OUT_DIR/bikeflow-backup-$STAMP"
mkdir -p "$OUT_DIR" "$ARCHIVE"
if [ -r /etc/bikeflow.env ]; then
  set -a
  # shellcheck disable=SC1091
  . /etc/bikeflow.env
  set +a
fi
log "start $STAMP -> $ARCHIVE"

# 1. Database: PostgreSQL custom dump when configured, otherwise SQLite copy.
if [ -n "${BIKEFLOW_DATABASE_URL:-}" ] && [[ "$BIKEFLOW_DATABASE_URL" == postgresql* ]]; then
  log "dumping PostgreSQL"
  pg_dump "$BIKEFLOW_DATABASE_URL" -Fc -f "$ARCHIVE/bikeflow.dump"
elif [ -f "$REPO/data/observations.sqlite" ]; then
  log "copying SQLite database"
  sqlite3 "$REPO/data/observations.sqlite" ".backup '$ARCHIVE/observations.sqlite'"
else
  log "no database configured; skipping DB dump"
fi

# 2. Models, manifests, static features, reports and configuration templates.
log "archiving models and evaluation artifacts"
paths=()
for path in data/models data/processed/v2/manifest.json data/processed/v2/station_spans.csv data/processed/v3/manifest.json data/processed/v3/station_spans.csv data/static/station_area_features.csv data/events/nyc_events.csv reports; do
  [ -e "$REPO/$path" ] && paths+=("$path")
done
if [ "${#paths[@]}" -gt 0 ]; then
  tar -czf "$ARCHIVE/artifacts.tar.gz" -C "$REPO" "${paths[@]}"
fi

if [ "${BIKEFLOW_BACKUP_RAW:-0}" = "1" ]; then
  log "archiving raw GBFS snapshots (opt-in)"
  RAW_ROOT="${BIKEFLOW_RAW_ROOT:-/data/bikeflow_raw}"
  tar -czf "$ARCHIVE/raw_gbfs.tar.gz" -C "$RAW_ROOT" gbfs
else
  log "raw GBFS snapshots skipped (set BIKEFLOW_BACKUP_RAW=1 to include)"
fi

( cd "$ARCHIVE" && sha256sum * > SHA256SUMS )
log "archive files: $(ls -1 "$ARCHIVE" | tr '\n' ' ')"
if [ -n "${BIKEFLOW_BACKUP_REMOTE:-}" ]; then
  if command -v rclone >/dev/null 2>&1; then
    log "uploading to $BIKEFLOW_BACKUP_REMOTE"
    rclone copy "$ARCHIVE" "$BIKEFLOW_BACKUP_REMOTE/$STAMP"
  elif command -v aws >/dev/null 2>&1; then
    log "uploading to s3://$BIKEFLOW_BACKUP_REMOTE/$STAMP"
    aws s3 sync "$ARCHIVE" "s3://$BIKEFLOW_BACKUP_REMOTE/$STAMP"
  else
    log "BIKEFLOW_BACKUP_REMOTE set but neither rclone nor aws CLI installed"
  fi
fi
log "done $ARCHIVE"
echo "$ARCHIVE"
