# 0003 Data Pipeline (Hydra -> Dataset -> split_glob)

## Status

Draft (implementation-aligned notes)

## Content
### `data_weno_cubic` structure

`data_weno_cubic` has the same HDF5 layout as the `linear` datasets, but the conservation law is a true cubic family with `param = (a, b, c)` instead of the linear special case.

For the `forward` split:

- `train` has `10` forward HDF5 files
- `valid` has `1` forward HDF5 file
- each `train` forward file contains `10000` records
- each `valid` forward file contains `1000` records

Each record is an HDF5 group named like `eid_0_sid_0`:

- `eid` identifies one fixed conservation law `f` (one fixed `(a, b, c)` tuple)
- `sid` identifies one initial condition for that `f`

Each record contains:

- `equation`
- `param`
- `cond_k`
- `cond_v`
- `qoi_k`
- `qoi_v`

Shapes:

- `param`: `(3,)`
- `cond_k`: `(100, 100, 1)`
- `cond_v`: `(100, 100, 1)`
- `qoi_k`: `(100, 100, 1)`
- `qoi_v`: `(100, 100, 1)`

Meaning:

- each record contains `100` `cond/qoi` pairs
- each pair contains `100` spatial grid points
- the last dimension `1` is the scalar field value `u`

Counts for `forward` data:

- different `f` in `train`: `1000`
- different `f` in `valid`: `10`
- different `f` in `train + valid`: `1010`
- different initial conditions per `f`: `100`
- `cond/qoi` pairs per initial condition: `100`

Concrete example:

- group: `eid_0_sid_0`
- `equation = consv_cubic_eid0_sid0_fwd_-0.81146836_0.46545625_-0.22184753_200`
- `param = [-0.81146836, 0.46545625, -0.22184753]`

## Goal

Make the train/eval data-selection path explicit and auditable:

- Which Hydra config chooses the dataset?
- Which code chooses `record` vs `operator-image` dataset class?
- Where does `split="train"` / `split="valid"` get converted into file globs?
- For a concrete run (e.g. `rec-bigA` eval), which actual HDF5 file was used?

This file is intended to let a new collaborator (or a new AI agent) verify the data path without reading the whole codebase.

## Shortest Chain (Train / Eval)

### Train (shortest path)

```text
src/icondino/train/train.py (Hydra entry: icondino_train)
  -> build_dataloaders(cfg) in src/icondino/train/build.py
    -> _build_dataset(split="train"/"valid")
      -> choose dataset class by cfg.data.instance_level
        -> IconPromptDataset(...) OR IconOperatorPromptDataset(...)
          -> pattern = cfg[f"{split}_glob"]
          -> glob.glob(pattern)
          -> (optional) forward_only filter on filename
```

### Eval (shortest path)

```text
src/icondino/eval/run_eval.py (Hydra entry: icondino_eval)
  -> build_eval_loader(cfg, demo_num)
    -> clone cfg.data / adjust demo_num
    -> choose dataset class by data.instance_level
      -> IconPromptDataset(split="valid", ...) OR IconOperatorPromptDataset(split="valid", ...)
        -> pattern = cfg["valid_glob"]
        -> glob.glob(pattern)
        -> (optional) forward_only filter on filename
```

## Train: Data Selection Code Path (Exact Lines)

### 1. Hydra train entry chooses `configs/icondino_train.yaml`

- `src/icondino/train/train.py:110`
  - `@hydra.main(..., config_name="icondino_train")`

### 2. Train entry builds dataloaders

- `src/icondino/train/train.py:119`
  - `train_loader, valid_loader = build_dataloaders(cfg)`

### 3. `build_dataloaders` builds both train and valid datasets

- `src/icondino/train/build.py:23`
  - `train_ds = _build_dataset(split="train", cfg=cfg)`
- `src/icondino/train/build.py:24`
  - `valid_ds = _build_dataset(split="valid", cfg=cfg)`

### 4. `_build_dataset` chooses dataset class from `cfg.data.instance_level`

- `src/icondino/train/build.py:14`
  - reads `cfg.data.instance_level` (default fallback `"record"`)
- `src/icondino/train/build.py:15`
  - `record` -> `IconPromptDataset(...)`
- `src/icondino/train/build.py:17`
  - `operator` / `operator_image` -> `IconOperatorPromptDataset(...)`

## Eval: Data Selection Code Path (Exact Lines)

### 1. Hydra eval entry chooses `configs/icondino_eval.yaml`

- `src/icondino/eval/run_eval.py:107`
  - `@hydra.main(..., config_name="icondino_eval")`

### 2. Eval loop rebuilds a loader for each `demo_num`

- `src/icondino/eval/run_eval.py:127`
  - reads `cfg.eval.demo_num_max`
- `src/icondino/eval/run_eval.py:129`
  - loops over `demos in range(max_demo + 1)`
- `src/icondino/eval/run_eval.py:130`
  - `loader = build_eval_loader(cfg, demo_num=demos)`

### 3. `build_eval_loader` forces `split="valid"`

- `src/icondino/eval/run_eval.py:35`
  - reads `instance_level`
- `src/icondino/eval/run_eval.py:37`
  - `record` -> `IconPromptDataset(split="valid", ...)`
- `src/icondino/eval/run_eval.py:39`
  - `operator` / `operator_image` -> `IconOperatorPromptDataset(split="valid", ...)`

### 4. Eval modifies `demo_num` / `sample_demo_num` before dataset construction

- `src/icondino/eval/run_eval.py:22`
  - clones `cfg.data` into `data_cfg`
- `src/icondino/eval/run_eval.py:23`
  - sets `data_cfg.demo_num = demo_num`
- `src/icondino/eval/run_eval.py:24`
  - operator-image branch condition
- `src/icondino/eval/run_eval.py:25`
  - operator-image: `sample_demo_num = demo_num`
- `src/icondino/eval/run_eval.py:27`
  - record: `sample_demo_num = cfg.eval.sample_demo_num`

## Where `split` Becomes a File Pattern (Exact Lines)

Both dataset classes use the same mechanism: `cfg[f"{split}_glob"]`.

### `IconPromptDataset` (record mode)

- `src/icondino/data/datasets/icon_prompts.py:31`
  - constructor signature
- `src/icondino/data/datasets/icon_prompts.py:34`
  - `pattern = str(cfg[f"{split}_glob"])`
- `src/icondino/data/datasets/icon_prompts.py:35`
  - `self.file_paths = sorted(glob.glob(pattern))`
- `src/icondino/data/datasets/icon_prompts.py:53`
  - if `forward_only`, skip filenames not containing `"forward"`

### `IconOperatorPromptDataset` (operator-image mode)

- `src/icondino/data/datasets/icon_prompts.py:159`
  - constructor signature
- `src/icondino/data/datasets/icon_prompts.py:162`
  - `pattern = str(cfg[f"{split}_glob"])`
- `src/icondino/data/datasets/icon_prompts.py:163`
  - `self.file_paths = sorted(glob.glob(pattern))`
- `src/icondino/data/datasets/icon_prompts.py:176`
  - if `forward_only`, skip filenames not containing `"forward"`

## Hydra Configs That Decide the Dataset (Exact Lines)

### Train defaults (record-mode by default)

- `configs/icondino_train.yaml:2`
  - default `data: weno_linear_forward`

### Eval defaults (also record-mode by default)

- `configs/icondino_eval.yaml:2`
  - default `data: weno_linear_forward`

### Record-mode data config (`weno_linear_forward`)

- `configs/data/weno_linear_forward.yaml:2`
  - dataset root
- `configs/data/weno_linear_forward.yaml:3`
  - `train_glob`
- `configs/data/weno_linear_forward.yaml:4`
  - `valid_glob`
- `configs/data/weno_linear_forward.yaml:5`
  - `forward_only: true`
- no `instance_level` field -> code falls back to `"record"`
  - fallback read at `src/icondino/train/build.py:14` and `src/icondino/eval/run_eval.py:35`

### Operator-image data config (`weno_linear_forward_operator_image_allsids`)

- `configs/data/weno_linear_forward_operator_image_allsids.yaml:5`
  - `train_glob`
- `configs/data/weno_linear_forward_operator_image_allsids.yaml:6`
  - `valid_glob`
- `configs/data/weno_linear_forward_operator_image_allsids.yaml:7`
  - `forward_only: true`
- `configs/data/weno_linear_forward_operator_image_allsids.yaml:9`
  - `instance_level: operator_image`

## Concrete Example: `rec-bigA` Latest Checkpoint Eval (Job `184686`)

This section records the exact data-selection path for the eval that used:

- checkpoint: `/scratch/e1583532/nano_dino/checkpoints/record_bigbatch_sched_sinkhorn_bs2048/latest.pt`

### What code path was used?

- eval entry: `src/icondino/eval/run_eval.py`
- data class (record mode): `IconPromptDataset(split="valid", ...)`
  - because `data.instance_level` was absent in `weno_linear_forward`, so fallback `"record"` was used

### What config was active? (printed in eval log)

From `rec-bigA-eval.o184686`:

- `rec-bigA-eval.o184686:36`
  - start of printed `data:` block
- `rec-bigA-eval.o184686:39`
  - `valid_glob: ${data.root}/valid*forward*.h5`
- `rec-bigA-eval.o184686:130`
  - `eval.checkpoint_path = /scratch/.../record_bigbatch_sched_sinkhorn_bs2048/latest.pt`
- `rec-bigA-eval.o184686:135`
  - checkpoint successfully loaded

### Pattern vs actual file (important)

`valid*forward*.h5` is a **glob pattern**, not a literal filename.

On this cluster, the pattern matches:

- `/scratch/e1583532/data/data_weno_linear/valid_consv_cubic_forward_stride200_10.h5`

There is also a backward file in the same directory:

- `/scratch/e1583532/data/data_weno_linear/valid_consv_cubic_backward_stride200_10.h5`

but it is excluded by:

- `configs/data/weno_linear_forward.yaml:5` (`forward_only: true`)
- plus filename filtering in dataset constructors
  - `src/icondino/data/datasets/icon_prompts.py:53`
  - `src/icondino/data/datasets/icon_prompts.py:176`

## Quick Debug Checklist (When Unsure Which Dataset Was Used)

1. Check the Hydra defaults file used by the entrypoint:
- train -> `configs/icondino_train.yaml`
- eval -> `configs/icondino_eval.yaml`

2. Check the selected `data` config:
- e.g. `configs/data/weno_linear_forward.yaml`
- or an override like `data=weno_linear_forward_operator_image_allsids`

3. Check `instance_level`:
- absent -> `record`
- `operator_image` -> operator dataset class

4. Confirm split in code:
- train path builds both `split="train"` and `split="valid"`
- eval path always uses `split="valid"`

5. Confirm actual glob match on disk:
- `ls /scratch/e1583532/data/data_weno_linear | rg '^valid.*forward.*\\.h5$'`

