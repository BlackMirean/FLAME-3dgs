#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SUBJECT_ID="$1"

HOME="$PROJECT_ROOT/.runtime/home" \
"$PROJECT_ROOT/.tools/miniforge3/bin/conda" run --prefix "$PROJECT_ROOT/.conda-envs/deca" python -m src.cli fuse \
  --subject-dir "$PROJECT_ROOT/data/processed/$SUBJECT_ID" \
  --mica-dir "$PROJECT_ROOT/outputs/experiments/mica/$SUBJECT_ID/mica_output" \
  --deca-dir "$PROJECT_ROOT/outputs/experiments/deca/$SUBJECT_ID/deca_output" \
  --output-dir "$PROJECT_ROOT/outputs/experiments/fusion/$SUBJECT_ID"
