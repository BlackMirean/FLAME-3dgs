#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SUBJECT_ID="${1:?usage: run_enhance.sh <subject_id> [clip_mm] [smoothing_iterations] [enhancement_strength]}"
CLIP_MM="${2:-}"
SMOOTHING_ITERATIONS="${3:-}"
ENHANCEMENT_STRENGTH="${4:-0.82}"

cd "$PROJECT_ROOT"

CMD=(
  "$PROJECT_ROOT/.tools/miniforge3/bin/conda" run --prefix "$PROJECT_ROOT/.conda-envs/deca" python -m src.cli enhance
  --subject-dir "$PROJECT_ROOT/data/processed/$SUBJECT_ID"
  --mica-dir "$PROJECT_ROOT/outputs/experiments/mica/$SUBJECT_ID/mica_output"
  --deca-dir "$PROJECT_ROOT/outputs/experiments/deca/$SUBJECT_ID/deca_output"
  --refined-dir "$PROJECT_ROOT/outputs/experiments/refinement/$SUBJECT_ID"
  --output-dir "$PROJECT_ROOT/outputs/experiments/enhancement/$SUBJECT_ID"
  --enhancement-strength "$ENHANCEMENT_STRENGTH"
)

if [[ -n "$CLIP_MM" ]]; then
  CMD+=(--clip-mm "$CLIP_MM")
fi

if [[ -n "$SMOOTHING_ITERATIONS" ]]; then
  CMD+=(--smoothing-iterations "$SMOOTHING_ITERATIONS")
fi

HOME="$PROJECT_ROOT/.runtime/home" "${CMD[@]}"
