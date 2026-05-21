#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python3 -m src.cli eval \
  --experiments-dir "$PROJECT_ROOT/outputs/experiments" \
  --output-dir "$PROJECT_ROOT/outputs/reports" \
  --config "$PROJECT_ROOT/configs/eval/default.json"

