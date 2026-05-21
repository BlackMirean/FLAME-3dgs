#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SUBJECT_ID="${1:?usage: run_enrich.sh <subject_id> [--force]}"
FORCE_FLAG="${2:-}"
REQUESTED_DEVICE="${HEADMESH_DEVICE:-auto}"
DEVICE="$("$PROJECT_ROOT/scripts/detect_device.sh" "$PROJECT_ROOT/.conda-envs/deca" "$REQUESTED_DEVICE")"

cd "$PROJECT_ROOT"

CMD=(
  "$PROJECT_ROOT/.tools/miniforge3/bin/conda" run --prefix "$PROJECT_ROOT/.conda-envs/deca" python -m src.cli enrich
  --subject-dir "$PROJECT_ROOT/data/processed/$SUBJECT_ID"
  --deca-dir "$PROJECT_ROOT/outputs/experiments/deca/$SUBJECT_ID/deca_output"
  --mica-dir "$PROJECT_ROOT/outputs/experiments/mica/$SUBJECT_ID/mica_output"
  --device "$DEVICE"
)

if [[ "$FORCE_FLAG" == "--force" ]]; then
  CMD+=(--force)
fi

HOME="$PROJECT_ROOT/.runtime/home" "${CMD[@]}"
