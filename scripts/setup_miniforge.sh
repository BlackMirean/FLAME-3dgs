#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOOLS_DIR="$PROJECT_ROOT/.tools"
INSTALLER="$TOOLS_DIR/Miniforge3-Linux-x86_64.sh"
INSTALL_PREFIX="$TOOLS_DIR/miniforge3"

mkdir -p "$TOOLS_DIR"

if [ ! -x "$INSTALL_PREFIX/bin/conda" ]; then
  if [ ! -f "$INSTALLER" ]; then
    curl -L "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh" -o "$INSTALLER"
  fi
  bash "$INSTALLER" -b -p "$INSTALL_PREFIX"
fi

"$INSTALL_PREFIX/bin/conda" --version

