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
REPO_ROOT="$PROJECT_ROOT/third_party/DECA"
MICA_ROOT="$PROJECT_ROOT/third_party/MICA"
MINIFORGE_PREFIX="$PROJECT_ROOT/.tools/miniforge3"
CONDA_BIN="$MINIFORGE_PREFIX/bin/conda"
DECA_ENV_PREFIX="$PROJECT_ROOT/.conda-envs/deca"
DECA_GENERIC_MODEL="$REPO_ROOT/data/generic_model.pkl"
MICA_GENERIC_MODEL="$MICA_ROOT/data/FLAME2020/generic_model.pkl"
FLAME_USERNAME="${FLAME_USERNAME:-}"
FLAME_PASSWORD="${FLAME_PASSWORD:-}"

mkdir -p "$REPO_ROOT/data"

if [ ! -f "$DECA_GENERIC_MODEL" ] && [ -f "$MICA_GENERIC_MODEL" ]; then
  cp "$MICA_GENERIC_MODEL" "$DECA_GENERIC_MODEL"
fi

if [ ! -f "$DECA_GENERIC_MODEL" ] && { [ -z "$FLAME_USERNAME" ] || [ -z "$FLAME_PASSWORD" ]; }; then
  echo "Set FLAME_USERNAME and FLAME_PASSWORD, or place generic_model.pkl in MICA/DECA first."
  exit 1
fi

FLAME_ZIP="$REPO_ROOT/data/FLAME2020.zip"

if [ ! -f "$DECA_GENERIC_MODEL" ]; then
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
    python3 - "$FLAME_ZIP" "$REPO_ROOT/data/FLAME2020" <<'PY'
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

  if [ -f "$REPO_ROOT/data/FLAME2020/generic_model.pkl" ]; then
    mv "$REPO_ROOT/data/FLAME2020/generic_model.pkl" "$DECA_GENERIC_MODEL"
  fi
  rm -f "$FLAME_ZIP"
fi

if [ -f "$DECA_GENERIC_MODEL" ] && [ -d "$MICA_ROOT" ] && [ ! -f "$MICA_GENERIC_MODEL" ]; then
  mkdir -p "$MICA_ROOT/data/FLAME2020"
  cp "$DECA_GENERIC_MODEL" "$MICA_GENERIC_MODEL"
fi

FILEID=1rp8kdyLPvErw2dTmqtjISRVvQLj6Yzje
FILENAME="$REPO_ROOT/data/deca_model.tar"

if [ -f "$FILENAME" ] && { file "$FILENAME" | grep -qi 'HTML' || [ "$(stat -c%s "$FILENAME")" -lt 1000000 ]; }; then
  rm -f "$FILENAME"
fi

if [ ! -f "$FILENAME" ]; then
  if [ -x "$CONDA_BIN" ] && [ -d "$DECA_ENV_PREFIX" ]; then
    "$CONDA_BIN" run --prefix "$DECA_ENV_PREFIX" python -m pip install gdown
    "$CONDA_BIN" run --prefix "$DECA_ENV_PREFIX" gdown --id "$FILEID" -O "$FILENAME"
  else
    wget --load-cookies /tmp/cookies.txt \
      "https://docs.google.com/uc?export=download&confirm=$(wget --quiet --save-cookies /tmp/cookies.txt --keep-session-cookies --no-check-certificate 'https://docs.google.com/uc?export=download&id='${FILEID} -O- | sed -rn 's/.*confirm=([0-9A-Za-z_]+).*/\\1\\n/p')&id=${FILEID}" \
      -O "$FILENAME"
    rm -f /tmp/cookies.txt
  fi
fi

if file "$FILENAME" | grep -qi 'HTML'; then
  echo "Downloaded deca_model.tar is an HTML page, not the model archive. Remove it and retry with gdown." >&2
  exit 1
fi

if [ ! -s "$FILENAME" ] || [ "$(stat -c%s "$FILENAME")" -lt 1000000 ]; then
  echo "Downloaded deca_model.tar is unexpectedly small. Please retry the download." >&2
  exit 1
fi

MISSING=()
[ -f "$REPO_ROOT/data/deca_model.tar" ] || MISSING+=("data/deca_model.tar")
[ -f "$REPO_ROOT/data/generic_model.pkl" ] || MISSING+=("data/generic_model.pkl")

if [ "${#MISSING[@]}" -gt 0 ]; then
  printf 'DECA asset setup is incomplete. Missing files:\n' >&2
  printf '  - %s\n' "${MISSING[@]}" >&2
  exit 1
fi

echo "DECA assets downloaded into project-local paths."
