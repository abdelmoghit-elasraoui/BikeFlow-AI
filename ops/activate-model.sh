#!/usr/bin/env bash
# Atomically switch the model version served by bikeflow-api and restart it.
# Usage: sudo ops/activate-model.sh <version>   (e.g. v5, v6)
# Rollback: sudo ops/activate-model.sh <previous version>; previous version is
# saved in /srv/bikeflow/data/previous_model.
set -euo pipefail
VERSION="${1:?usage: activate-model.sh <version>}"
REPO="${BIKEFLOW_REPO:-/srv/bikeflow}"
MODEL_DIR="$REPO/data/models/$VERSION"
[ -f "$MODEL_DIR/metadata.json" ] || { echo "Missing $MODEL_DIR/metadata.json" >&2; exit 1; }
"$REPO/.venv/bin/python" - "$MODEL_DIR" <<'PY'
import json, sys
from pathlib import Path
model = Path(sys.argv[1])
metadata = json.loads((model / "metadata.json").read_text())
for horizon in (30, 60):
    for flow in ("departures", "arrivals"):
        path = model / f"{horizon}min_{flow}.txt"
        if not path.exists():
            raise SystemExit(f"Missing model artifact: {path}")
if metadata.get("failure_package"):
    failure_path = model / "failure_metadata.json"
    if not failure_path.exists():
        raise SystemExit(f"Missing failure metadata: {failure_path}")
    failure = json.loads(failure_path.read_text())
    if not failure.get("features"):
        raise SystemExit("Failure metadata has no feature list")
    for horizon in ("30min", "60min"):
        for outcome in ("new_empty", "new_full", "new_any"):
            entry = failure.get("models", {}).get(horizon, {}).get(outcome)
            filename = entry.get("model_file") if entry else None
            if not filename or not (model / filename).is_file():
                raise SystemExit(f"Missing failure artifact: {horizon} {outcome}")
    duration = failure.get("duration_model") or {}
    if duration:
        filename = duration.get("model_file")
        if not filename or not (model / filename).is_file():
            raise SystemExit(f"Missing failure duration artifact: {filename}")
    print("validated failure package", failure.get("version"), len(failure["features"]), "features")
print("validated", metadata.get("version"), metadata.get("dataset_hash", "")[:12])
PY
PREVIOUS="$(cat "$REPO/data/active_model" 2>/dev/null || echo v5)"
printf '%s\n' "$PREVIOUS" > "$REPO/data/previous_model"
printf '%s\n' "$VERSION" > "$REPO/data/active_model.tmp"
mv "$REPO/data/active_model.tmp" "$REPO/data/active_model"
chown bikeflow:bikeflow "$REPO/data/active_model" "$REPO/data/previous_model"
chmod 644 "$REPO/data/active_model" "$REPO/data/previous_model"
systemctl restart bikeflow-api
sleep 3
systemctl is-active bikeflow-api
curl -fsS http://127.0.0.1:8000/health
echo
echo "ACTIVE_MODEL=$VERSION PREVIOUS_MODEL=$PREVIOUS"
