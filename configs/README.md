# Configs

This folder stores project-owned experiment configs. They are intentionally separate from `third_party/dinov2` and `third_party/icon_tutorial` so upstream updates stay clean.

## Layout

- `exp/`: top-level experiment presets
- `data/`: dataset and path settings
- `model/`: backbone/head/meta-arch settings
- `train/`: optimizer, schedule, distillation, runtime settings
