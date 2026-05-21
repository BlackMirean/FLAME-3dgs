#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SUBJECT_ID="${1:?usage: run_pixel3dmm.sh <subject_id> [prediction_types] [device]}"
PREDICTION_TYPES="${2:-uv_map,normals}"
REQUESTED_DEVICE="${3:-${HEADMESH_DEVICE:-auto}}"
DEVICE="$("$PROJECT_ROOT/scripts/detect_device.sh" "$PROJECT_ROOT/.conda-envs/p3dmm" "$REQUESTED_DEVICE")"

cd "$PROJECT_ROOT"

HOME="$PROJECT_ROOT/.runtime/home" \
"$PROJECT_ROOT/.tools/miniforge3/bin/conda" run --prefix "$PROJECT_ROOT/.conda-envs/p3dmm" python -m src.cli pixel3dmm \
  --subject-dir "$PROJECT_ROOT/data/processed/$SUBJECT_ID" \
  --pixel3dmm-root "$PROJECT_ROOT/third_party/Pixel3DMM" \
  --output-dir "$PROJECT_ROOT/outputs/experiments/pixel3dmm/$SUBJECT_ID" \
  --deca-dir "$PROJECT_ROOT/outputs/experiments/deca/$SUBJECT_ID/deca_output" \
  --mica-dir "$PROJECT_ROOT/outputs/experiments/mica/$SUBJECT_ID/mica_output" \
  --prediction-types "$PREDICTION_TYPES" \
  --device "$DEVICE"
