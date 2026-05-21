#!/usr/bin/env bash
set -euo pipefail

urle () {
  [[ "${1}" ]] || return 1
  local LANG=C i x
  for (( i = 0; i < ${#1}; i++ )); do
    x="${1:i:1}"
    [[ "${x}" == [a-zA-Z0-9.~-] ]] && echo -n "${x}" || printf '%%%02X' "'${x}"
  done
  echo
}

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="$PROJECT_ROOT/third_party/MICA"
DECA_ROOT="$PROJECT_ROOT/third_party/DECA"
MINIFORGE_PREFIX="$PROJECT_ROOT/.tools/miniforge3"
CONDA_BIN="$MINIFORGE_PREFIX/bin/conda"
ENV_PREFIX="$PROJECT_ROOT/.conda-envs/mica"
MICA_GENERIC_MODEL="$REPO_ROOT/data/FLAME2020/generic_model.pkl"
DECA_GENERIC_MODEL="$DECA_ROOT/data/generic_model.pkl"
FLAME_USERNAME="${FLAME_USERNAME:-}"
FLAME_PASSWORD="${FLAME_PASSWORD:-}"

if [ ! -x "$CONDA_BIN" ] || [ ! -d "$ENV_PREFIX" ]; then
  echo "MICA environment is missing. Run scripts/setup_miniforge.sh and scripts/setup_mica_env.sh first."
  exit 1
fi

mkdir -p "$REPO_ROOT/data/pretrained" "$REPO_ROOT/data/FLAME2020"

if [ ! -f "$MICA_GENERIC_MODEL" ] && [ -f "$DECA_GENERIC_MODEL" ]; then
  cp "$DECA_GENERIC_MODEL" "$MICA_GENERIC_MODEL"
fi

if [ ! -f "$MICA_GENERIC_MODEL" ] && { [ -z "$FLAME_USERNAME" ] || [ -z "$FLAME_PASSWORD" ]; }; then
  echo "Set FLAME_USERNAME and FLAME_PASSWORD, or place generic_model.pkl in MICA/DECA first."
  exit 1
fi

FLAME_ZIP="$REPO_ROOT/data/FLAME2020.zip"

if [ ! -f "$MICA_GENERIC_MODEL" ]; then
  USERNAME_ENC="$(urle "$FLAME_USERNAME")"
  PASSWORD_ENC="$(urle "$FLAME_PASSWORD")"

  wget --post-data "username=$USERNAME_ENC&password=$PASSWORD_ENC" \
    'https://download.is.tue.mpg.de/download.php?domain=flame&sfile=FLAME2020.zip&resume=1' \
    -O "$FLAME_ZIP" \
    --no-check-certificate \
    --continue

  if command -v unzip >/dev/null 2>&1; then
    unzip -o "$FLAME_ZIP" -d "$REPO_ROOT/data/FLAME2020"
  else
    "$CONDA_BIN" run --prefix "$ENV_PREFIX" python - "$FLAME_ZIP" "$REPO_ROOT/data/FLAME2020" <<'PY'
import pathlib
import sys
import zipfile

zip_path = pathlib.Path(sys.argv[1])
out_dir = pathlib.Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)

with zipfile.ZipFile(zip_path) as zf:
    zf.extractall(out_dir)
PY
  fi

  rm -f "$FLAME_ZIP"
fi

if [ -f "$MICA_GENERIC_MODEL" ] && [ -d "$DECA_ROOT" ] && [ ! -f "$DECA_GENERIC_MODEL" ]; then
  mkdir -p "$DECA_ROOT/data"
  cp "$MICA_GENERIC_MODEL" "$DECA_GENERIC_MODEL"
fi

if [ ! -f "$REPO_ROOT/data/pretrained/mica.tar" ]; then
  "$CONDA_BIN" run --prefix "$ENV_PREFIX" python -m pip install gdown
  "$CONDA_BIN" run --prefix "$ENV_PREFIX" gdown --id 1bYsI_spptzyuFmfLYqYkcJA6GZWZViNt -O "$REPO_ROOT/data/pretrained/mica.tar"
fi

MISSING=()
[ -f "$REPO_ROOT/data/pretrained/mica.tar" ] || MISSING+=("data/pretrained/mica.tar")
[ -f "$REPO_ROOT/data/FLAME2020/generic_model.pkl" ] || MISSING+=("data/FLAME2020/generic_model.pkl")
[ -f "$REPO_ROOT/data/FLAME2020/head_template.obj" ] || MISSING+=("data/FLAME2020/head_template.obj")
[ -f "$REPO_ROOT/data/FLAME2020/landmark_embedding.npy" ] || MISSING+=("data/FLAME2020/landmark_embedding.npy")

if [ "${#MISSING[@]}" -gt 0 ]; then
  printf 'MICA asset setup is incomplete. Missing files:\n' >&2
  printf '  - %s\n' "${MISSING[@]}" >&2
  exit 1
fi

echo "MICA assets downloaded into project-local paths."
