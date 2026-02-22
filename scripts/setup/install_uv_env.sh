#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install --user uv
fi

echo "Detected uv: $(command -v uv)"
echo "uv version: $(uv --version)"
echo "UV_CACHE_DIR=${UV_CACHE_DIR:-<unset>}"
echo "uv cache dir: $(uv cache dir)"
echo "uv python dir: $(uv python dir 2>/dev/null || echo '<unknown>')"

if [ ! -d .venv ]; then
  uv_python="${UV_PYTHON_VERSION:-3.11.4}"
  uv venv --python "$uv_python"
  echo "Created .venv"
else
  echo ".venv already exists (skip recreate): $(.venv/bin/python -V 2>/dev/null || echo 'unknown python')"
fi

if [ "${UV_INSTALL_EDITABLES:-0}" = "1" ]; then
  uv pip install --python .venv/bin/python -e .[train,dev]
  if [ "${UV_INSTALL_DINOV2_EDITABLE:-0}" = "1" ]; then
    uv pip install --python .venv/bin/python -e third_party/dinov2
  fi
  echo "Editable installs completed."
else
  echo "Skip package installs by default."
  echo "Set UV_INSTALL_EDITABLES=1 to install this repo into .venv."
  echo "Set UV_INSTALL_DINOV2_EDITABLE=1 as well to install third_party/dinov2."
fi

echo "ICON tutorial datagen extras (jax/haiku/einshape) are intentionally not installed here."
