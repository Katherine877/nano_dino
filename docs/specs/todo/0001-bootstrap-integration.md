# 0001 Bootstrap Integration

## Goal

Set up a reusable monorepo scaffold for DINOv2 + ICON integration on the cluster.

## Acceptance (initial)

- [x] Upstream repos added as submodules (`dinov2`, `icon_tutorial`)
- [x] Local package scaffold under `src/icondino/`
- [x] Local dry-run train/eval entrypoints run successfully
- [x] Runtime-heavy paths (`data`, `checkpoints`, `outputs`) linked to `/scratch`
- [ ] Real ICON HDF5 adapter wired into local dataset loader
- [ ] DINOv2 training loop integration with `IconMetaArch`
