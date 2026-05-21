#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python3 -m src.cli preprocess \
  --input-dir "$PROJECT_ROOT/data/raw" \
  --output-dir "$PROJECT_ROOT/data/processed" \
  --config "$PROJECT_ROOT/configs/preprocess/default.json"

