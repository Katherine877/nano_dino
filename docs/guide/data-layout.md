# Data Layout

Keep large PDE datasets off-repo. In this cluster setup, top-level `data/` is a symlink to scratch-backed storage.

Recommended layout:

- `data/raw/`: original HDF5 files (train/valid)
- `data/processed/`: any converted caches / patchified tensors
- `data/cache/`: temporary caches / stats
- `data/splits/`: optional split manifests (stored on scratch in the current symlink setup)

Versioned metadata and inventories should live under `docs/registry/` or `configs/`.
