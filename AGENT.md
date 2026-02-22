# AGENT.md

## Project Goal

Train an ICON-style operator-learning model using a DINOv2-style training framework, while maximizing upstream reuse.

## Repo Rules

- Keep upstream repos in `third_party/` unchanged unless a patch is unavoidable.
- Put all project-specific logic in `src/icondino/`.
- Do not commit large data, checkpoints, or outputs.
- On this cluster, `data/`, `checkpoints/`, and `outputs/` should be top-level symlinks to `/scratch` (use `scripts/setup/link_runtime_to_scratch.sh`).
- Prefer config-driven paths (`ICON_DATA_ROOT`, `ICON_OUTPUT_ROOT`, `ICON_CKPT_ROOT`).
- Keep docs in the four-way layout: `docs/guide`, `docs/specs`, `docs/worklog`, `docs/registry`.

## Common Commands

- `bash scripts/setup/init_submodules.sh`
- `bash scripts/setup/link_runtime_to_scratch.sh`
- `bash scripts/setup/install_uv_env.sh`
- `bash scripts/local/train.sh`
- `bash scripts/local/eval.sh`

## Data Policy

- Real PDE/WENO data lives off-repo (cluster storage or symlinked path).
- Repo `data/` is a symlinked mount point to scratch-backed storage.
