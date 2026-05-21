#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MINIFORGE_PREFIX="$PROJECT_ROOT/.tools/miniforge3"
CONDA_BIN="$MINIFORGE_PREFIX/bin/conda"
ENV_PREFIX="$PROJECT_ROOT/.conda-envs/mica"
PYTHON_VERSION="${MICA_PYTHON_VERSION:-3.9}"

if [ ! -x "$CONDA_BIN" ]; then
  echo "Miniforge is not installed. Run scripts/setup_miniforge.sh first."
  exit 1
fi

if [ ! -d "$PROJECT_ROOT/third_party/MICA" ]; then
  echo "MICA repository is missing. Clone it into third_party first."
  exit 1
fi

if [ ! -d "$ENV_PREFIX" ]; then
  "$CONDA_BIN" create -y --prefix "$ENV_PREFIX" "python=$PYTHON_VERSION" pip
fi

"$CONDA_BIN" run --prefix "$ENV_PREFIX" python -m pip install --upgrade pip setuptools wheel
"$CONDA_BIN" run --prefix "$ENV_PREFIX" python -m pip install \
  torch==2.8.0 \
  torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cu128
"$CONDA_BIN" run --prefix "$ENV_PREFIX" python -m pip install \
  numpy==1.26.4 \
  scipy==1.11.4 \
  opencv-python-headless \
  pillow \
  scikit-image \
  trimesh \
  loguru \
  tqdm \
  yacs \
  face-alignment \
  easydict \
  pyyaml

"$CONDA_BIN" run --prefix "$ENV_PREFIX" python -m pip install --no-build-isolation chumpy==0.70

"$CONDA_BIN" run --prefix "$ENV_PREFIX" python --version
