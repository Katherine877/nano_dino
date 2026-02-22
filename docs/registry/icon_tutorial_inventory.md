# ICON Tutorial Inventory (from checked-in upstream code)

This note summarizes what is present in `third_party/icon_tutorial` as of the currently pinned submodule commit.

## Data / Equation Generation

- Training data is configured via `third_party/icon_tutorial/configs/data/weno_all.yaml`.
- Default file patterns point to WENO-generated HDF5 files (`train*.h5`, `valid*.h5`).
- Data generation entrypoint is `third_party/icon_tutorial/src/datagen/generate.py`.
- The implemented generator in that file is a 1D scalar conservation-law family with cubic flux:
  - PDE form documented in code: `du/dt + d(a * u^3 + b * u^2 + c * u)/dx = 0`
- Numerical solver path uses WENO code in `third_party/icon_tutorial/src/datagen/weno/`.
- Datagen script template is `third_party/icon_tutorial/scripts/datagen.sh` (train/valid split generation).

## Training / Validation in ICON Tutorial

- Main train entrypoint: `third_party/icon_tutorial/src/train.py`
- Hydra config root: `third_party/icon_tutorial/configs/default.yaml`
- Training uses:
  - model config (`configs/model/icon_lm_5m.yaml`)
  - loss config (`configs/loss/icon_lm.yaml`)
  - optimizer config (`configs/opt/default.yaml`)
  - data config (`configs/data/weno_all.yaml`)
  - accuracy mode config (`configs/acc/aggress.yaml` or `conserve.yaml`)
- During training, validation error is reported for `demo_num = 0..cfg.data.demo_num` (in-context demo count sweep).

## Benchmark Signal (what exists today)

The repo appears to provide a WENO conservation-law tutorial benchmark rather than a large benchmark suite:
- train/valid splits of generated WENO HDF5 data
- validation error measured while varying the number of demos (in-context prompts)
- plotting/visualization hooks for predictions vs labels during training

If you want a broader benchmark matrix (OOD flux families, resolution shifts, etc.), that will be a project extension in this repo.
