#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

PYTHONPATH="${PYTHONPATH:-}:src" python3 -m icondino.train.train --config configs/exp/icon_dinov2_small.yaml --dry-run
