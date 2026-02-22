#!/usr/bin/env bash
set -euo pipefail

# Cluster-specific module loads go here.
# module load cuda/12.1
# module load python/3.11

export ICON_DATA_ROOT="${ICON_DATA_ROOT:-$PBS_O_WORKDIR/data}"
export ICON_OUTPUT_ROOT="${ICON_OUTPUT_ROOT:-$PBS_O_WORKDIR/outputs}"
export ICON_CKPT_ROOT="${ICON_CKPT_ROOT:-$PBS_O_WORKDIR/checkpoints}"
