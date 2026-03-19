#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
repo_name="$(basename "$repo_root")"
scratch_root="${MY_SCRATCH:-/scratch/${USER:?USER is not set}}"
runtime_root="${ICON_RUNTIME_ROOT:-$scratch_root/$repo_name}"
data_root="${ICON_DATA_ROOT:-$scratch_root/data}"

mkdir -p "$runtime_root"
mkdir -p "$data_root"

link_one() {
  local name="$1"
  local dst="${2:-$runtime_root/$name}"
  local src="$repo_root/$name"

  mkdir -p "$dst"

  if [ -L "$src" ]; then
    local cur
    cur="$(readlink "$src")"
    if [ "$cur" = "$dst" ]; then
      echo "[link] $name already linked -> $dst"
      return 0
    fi
    rm "$src"
  elif [ -e "$src" ]; then
    echo "[link] moving existing $src contents to $dst"
    if command -v rsync >/dev/null 2>&1; then
      rsync -a "$src/" "$dst/"
    else
      cp -a "$src/." "$dst/" || true
    fi
    rm -rf "$src"
  fi

  ln -s "$dst" "$src"
  echo "[link] $src -> $dst"
}

link_one data "$data_root"
link_one checkpoints
link_one outputs
