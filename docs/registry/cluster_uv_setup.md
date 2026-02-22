# Cluster UV Setup (Observed on 2026-02-22)

## Detected state

- `uv` binary: `/home/svu/e1583532/.local/bin/uv`
- `uv` version: `0.9.24`
- `UV_CACHE_DIR`: `/scratch/e1583532/uv_cache`
- `uv cache dir`: `/scratch/e1583532/uv_cache`
- `uv python dir`: `/home/svu/e1583532/.local/share/uv/python`

## Source of cache config

From `~/.bashrc`:
- `export MY_SCRATCH="/scratch/e1583532"`
- `export UV_CACHE_DIR="$MY_SCRATCH/uv_cache"`

## Implication for this repo

Repo setup scripts should avoid reinstalling `uv` or re-downloading dependencies unless explicitly requested.
`uv` Python install dir remains under `/home` for now (not migrated to scratch).
