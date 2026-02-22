# Storage And Runtime Paths

## Cluster layout (current default)

- Repo lives under `/home` (source code only)
- Runtime-heavy paths live under `/scratch/$USER/nano_dino/`
- Top-level repo paths `data/` and `checkpoints/` are local symlinks to scratch

## Why

PDE datasets and checkpoints grow quickly and should not consume home quota.

## Current policy

- `data/` -> symlink to scratch
- `checkpoints/` -> symlink to scratch
- `outputs/` -> symlink to scratch
