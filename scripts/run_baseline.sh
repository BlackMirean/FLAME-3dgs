#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASELINE_NAME="${1:?usage: run_baseline.sh <mica|deca> <subject_id>}"
SUBJECT_ID="${2:?usage: run_baseline.sh <mica|deca> <subject_id>}"
OUTPUT_DIR="$PROJECT_ROOT/outputs/experiments/$BASELINE_NAME/$SUBJECT_ID"

cd "$PROJECT_ROOT"

python3 -m src.cli baseline \
  --baseline "$BASELINE_NAME" \
  --subject-dir "$PROJECT_ROOT/data/processed/$SUBJECT_ID" \
  --output-dir "$OUTPUT_DIR"

STATUS="$(python3 - <<PY
import json
from pathlib import Path

status_path = Path(${OUTPUT_DIR@Q}) / 'baseline_status.json'
data = json.loads(status_path.read_text())
print(data['status'])
PY
)"

if [[ "$STATUS" != "ready_for_integration" ]]; then
  python3 - <<PY
import json
from pathlib import Path

status_path = Path(${OUTPUT_DIR@Q}) / 'baseline_status.json'
data = json.loads(status_path.read_text())
raise SystemExit(
    f"Baseline {data['baseline']} is not ready: {data['status']} | {data['message']}"
)
PY
fi

bash "$OUTPUT_DIR/run_command.sh"
