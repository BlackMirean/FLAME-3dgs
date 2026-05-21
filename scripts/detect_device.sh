#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_PREFIX="${1:?usage: detect_device.sh <env_prefix> [requested_device]}"
REQUESTED_DEVICE="${2:-${HEADMESH_DEVICE:-auto}}"
RUNTIME_HOME="$PROJECT_ROOT/.runtime/home"
CONDA_BIN="$PROJECT_ROOT/.tools/miniforge3/bin/conda"

mkdir -p "$(dirname "$RUNTIME_HOME")"

case "$REQUESTED_DEVICE" in
  cpu)
    printf 'cpu\n'
    exit 0
    ;;
  auto)
    PROBE_DEVICE="cuda"
    ;;
  cuda*)
    PROBE_DEVICE="$REQUESTED_DEVICE"
    ;;
  *)
    printf '%s\n' "$REQUESTED_DEVICE"
    exit 0
    ;;
esac

if [[ ! -x "$CONDA_BIN" || ! -d "$ENV_PREFIX" ]]; then
  printf 'cpu\n'
  exit 0
fi

if HOME="$RUNTIME_HOME" "$CONDA_BIN" run --prefix "$ENV_PREFIX" python - <<PY >/dev/null 2>&1
import torch

device = ${PROBE_DEVICE@Q}
if not torch.cuda.is_available():
    raise SystemExit(1)

tensor_a = torch.randn(32, 32, device=device)
tensor_b = torch.randn(32, 32, device=device)
_ = (tensor_a @ tensor_b).mean().item()
PY
then
  printf '%s\n' "$PROBE_DEVICE"
else
  printf 'cpu\n'
fi
