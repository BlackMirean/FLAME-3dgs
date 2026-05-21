#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
THIRD_PARTY="$PROJECT_ROOT/third_party"

mkdir -p "$THIRD_PARTY"

clone_or_update() {
  local name="$1"
  local url="$2"
  local commit="$3"
  local dest="$THIRD_PARTY/$name"

  if [ ! -d "$dest/.git" ]; then
    git clone "$url" "$dest"
  fi

  git -C "$dest" fetch --all --tags
  git -C "$dest" checkout "$commit"
}

clone_or_update "MICA" "https://github.com/Zielon/MICA.git" "af22e7a5810d474bc28a1433db533723d6bd2b07"
clone_or_update "DECA" "https://github.com/yfeng95/DECA.git" "a11554ae2a2b0f3998cf1fa94dd4db03babb34a2"
clone_or_update "Pixel3DMM" "https://github.com/SimonGiebenhain/pixel3dmm.git" "fcd1fa973c7715b02a8948dfc679dff53cf85924"

echo "third_party repositories are ready."
