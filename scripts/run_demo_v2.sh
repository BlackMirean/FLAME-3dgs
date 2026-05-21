#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SUBJECT_ID="${1:?usage: run_demo_v2.sh <subject_id> [warmup_steps] [joint_steps]}"
WARMUP_STEPS="${2:-60}"
JOINT_STEPS="${3:-140}"
REQUESTED_DEVICE="${HEADMESH_DEVICE:-auto}"
DEVICE="$("$PROJECT_ROOT/scripts/detect_device.sh" "$PROJECT_ROOT/.conda-envs/deca" "$REQUESTED_DEVICE")"

cd "$PROJECT_ROOT"

./scripts/run_pixel3dmm.sh "$SUBJECT_ID" uv_map,normals "$REQUESTED_DEVICE"

HOME="$PROJECT_ROOT/.runtime/home" \
"$PROJECT_ROOT/.tools/miniforge3/bin/conda" run --prefix "$PROJECT_ROOT/.conda-envs/deca" python -m src.cli refine \
  --subject-dir "$PROJECT_ROOT/data/processed/$SUBJECT_ID" \
  --mica-dir "$PROJECT_ROOT/outputs/experiments/mica/$SUBJECT_ID/mica_output" \
  --deca-dir "$PROJECT_ROOT/outputs/experiments/deca/$SUBJECT_ID/deca_output" \
  --fusion-dir "$PROJECT_ROOT/outputs/experiments/fusion/$SUBJECT_ID" \
  --pixel3dmm-dir "$PROJECT_ROOT/outputs/experiments/pixel3dmm/$SUBJECT_ID" \
  --output-dir "$PROJECT_ROOT/outputs/experiments/refinement_v2/$SUBJECT_ID" \
  --deca-root "$PROJECT_ROOT/third_party/DECA" \
  --device "$DEVICE" \
  --silhouette-weight-scale 0.25 \
  --warmup-steps "$WARMUP_STEPS" \
  --joint-steps "$JOINT_STEPS"

HOME="$PROJECT_ROOT/.runtime/home" \
"$PROJECT_ROOT/.tools/miniforge3/bin/conda" run --prefix "$PROJECT_ROOT/.conda-envs/deca" python -m src.cli enhance \
  --subject-dir "$PROJECT_ROOT/data/processed/$SUBJECT_ID" \
  --mica-dir "$PROJECT_ROOT/outputs/experiments/mica/$SUBJECT_ID/mica_output" \
  --deca-dir "$PROJECT_ROOT/outputs/experiments/deca/$SUBJECT_ID/deca_output" \
  --refined-dir "$PROJECT_ROOT/outputs/experiments/refinement_v2/$SUBJECT_ID" \
  --output-dir "$PROJECT_ROOT/outputs/experiments/enhancement_v2/$SUBJECT_ID"
