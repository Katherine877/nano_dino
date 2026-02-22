# Quickstart

## 1. Prepare submodules

```bash
bash scripts/setup/init_submodules.sh
```

## 2. Link runtime storage to scratch (cluster)

```bash
bash scripts/setup/link_runtime_to_scratch.sh
```

This creates/refreshes top-level `data/`, `checkpoints/`, and `outputs/` symlinks pointing to `/scratch/$USER/nano_dino/` (or `$MY_SCRATCH/nano_dino/` if `MY_SCRATCH` is set).

## 3. Prepare uv environment (minimal/idempotent)

```bash
bash scripts/setup/install_uv_env.sh
```

## 4. Dry run

```bash
bash scripts/local/train.sh
bash scripts/local/eval.sh
```
