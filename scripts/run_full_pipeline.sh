#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SUBJECT_ID="${1:?usage: run_full_pipeline.sh <subject_id> [variant]}"
VARIANT="${2:-v2}"

cd "$PROJECT_ROOT"

bash ./scripts/run_preprocess.sh
bash ./scripts/run_baseline.sh mica "$SUBJECT_ID"
bash ./scripts/run_baseline.sh deca "$SUBJECT_ID"
bash ./scripts/run_fusion.sh "$SUBJECT_ID"

case "$VARIANT" in
  v0|baseline)
    bash ./scripts/run_refine.sh "$SUBJECT_ID"
    bash ./scripts/run_enhance.sh "$SUBJECT_ID"
    ;;
  v1)
    bash ./scripts/run_demo_v1.sh "$SUBJECT_ID"
    ;;
  v2)
    bash ./scripts/run_demo_v2.sh "$SUBJECT_ID"
    ;;
  *)
    echo "Unsupported variant: $VARIANT" >&2
    echo "Supported variants: baseline|v0|v1|v2" >&2
    exit 1
    ;;
esac
