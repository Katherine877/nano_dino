# 0005 Precision / AMP (Auto Mixed Precision)

还没有正式训练过，效果未知。

## Goal

Add AMP support to speed up training/eval/probe on H100/H200 while preserving numerical stability for DINO/iBOT components.

Default behavior remain unchanged.

## Current Default (Backward-Compatible)

- Default precision mode is still `none` (FP32 path)
- AMP is opt-in via config

## Config Interfaces

1. 默认加一个配置开关（不破坏现有行为）
- 例如：
    - train.mixed_precision: none | bf16 | fp16（默认 none）
    - eval.mixed_precision: none | bf16 | fp16（默认跟随 train 或单独设）
2. 训练主循环用 autocast
- 包在 model.compute_losses(...) 外层（train.py (line 496)）
- BF16 先上，不用 scaler
3. 对数值敏感部分保 FP32（关键）
- Sinkhorn-Knopp（dino_ibot.py）
- teacher target/softmax/centering 更新（meta_arch.py）
    做法：
- 在这些函数内部显式 .float()
- 或局部 autocast(enabled=False)
4. Eval / probe 也开 AMP（提高吞吐）
    run_eval.py
    src/icondino/probe/train_*
    src/icondino/probe/eval_*

### Training

Config file:
- `configs/train/runtime.yaml`

Field:
- `train.mixed_precision: none | bf16 | fp16`

Default:
- `train.mixed_precision: none`

Notes:
- `bf16` is the recommended first choice on H100/H200
- `fp16` enables `GradScaler`

### Main Eval

Config file:
- `configs/icondino_eval.yaml`

Field:
- `eval.mixed_precision: none | bf16 | fp16`

Default:
- `eval.mixed_precision: ${train.mixed_precision}` (follows train setting unless overridden)

### Probe Train / Eval

Probe train configs (`probe.mixed_precision`, default follows `train.mixed_precision`):
- `configs/icondino_probe_patch_train.yaml`
- `configs/icondino_probe_global_train.yaml`
- `configs/icondino_probe_global_mlp_train.yaml`

Probe eval configs (`eval.mixed_precision`, default follows `train.mixed_precision`):
- `configs/icondino_probe_patch_eval.yaml`
- `configs/icondino_probe_global_eval.yaml`
- `configs/icondino_probe_global_mlp_eval.yaml`

## Code Interfaces (Implementation Points)

### Common AMP Utility

File:
- `src/icondino/utils/amp_utils.py`

Functions:
- `normalize_mixed_precision(mode)`
- `autocast_context(device, mode)`
- `make_grad_scaler(device, mode)`
- `is_scaler_enabled(scaler)`

Behavior:
- `none` -> no autocast
- `bf16` -> CUDA autocast(bfloat16), no GradScaler
- `fp16` -> CUDA autocast(float16), with GradScaler

### Training Loop AMP

File:
- `src/icondino/train/train.py`

Key integration points:
- Parse mode + create scaler:
  - `src/icondino/train/train.py:448`
  - `src/icondino/train/train.py:449`
- Wrap main forward/loss in autocast:
  - `src/icondino/train/train.py:500`
- FP16 scaler path (`scale/backward/step/update`) and non-scaler path:
  - `src/icondino/train/train.py:502`
  - `src/icondino/train/train.py:509`
- `valid-smoke` also wrapped in autocast:
  - `src/icondino/train/train.py:554`

### Eval AMP

File:
- `src/icondino/eval/run_eval.py`

Key integration points:
- Resolve eval AMP mode:
  - `src/icondino/eval/run_eval.py:129`
- Teacher/student inference forward uses autocast:
  - `src/icondino/eval/run_eval.py:138`
- Eval loss monitor (`compute_losses`) uses autocast:
  - `src/icondino/eval/run_eval.py:164`
  - `src/icondino/eval/run_eval.py:177`

### Probe AMP (All Probe Variants)

Files:
- `src/icondino/probe/train_patch_probe.py`
- `src/icondino/probe/eval_patch_probe.py`
- `src/icondino/probe/train_global_probe.py`
- `src/icondino/probe/eval_global_probe.py`
- `src/icondino/probe/train_global_mlp_probe.py`
- `src/icondino/probe/eval_global_mlp_probe.py`

Behavior:
- Backbone feature extraction under autocast
- Probe forward under autocast
- FP16 probe training uses GradScaler
- BF16 probe training runs without GradScaler

## Numerical-Stability Rules (Important)

DINO/iBOT teacher-target formation and center updates are kept in FP32 even when AMP is enabled.

### Sinkhorn / Softmax / Student Log-Probs / Center EMA (FP32)

File:
- `src/icondino/losses/dino_ibot.py`

Implemented by explicit `.float()` in:
- `teacher_probs_with_center(...)`
- `teacher_probs_with_sinkhorn(...)`
- `student_log_probs(...)`
- `update_center_ema(...)`

### Teacher Target + Center Update Paths (autocast disabled locally)

File:
- `src/icondino/models/meta_arch.py`

Implemented by local helper:
- `_autocast_disabled_ctx(...)`

Applied to:
- teacher target creation (`_teacher_probs`)
- center EMA updates in `compute_losses(...)`

This is to reduce AMP-induced instability in:
- `Sinkhorn-Knopp`
- centering
- teacher probability computation

## Example Overrides

### Train (BF16)

```bash
... python -m icondino.train.train train.mixed_precision=bf16
```

### Eval (BF16, explicit override)

```bash
... python -m icondino.eval.run_eval train.mixed_precision=none eval.mixed_precision=bf16
```

### Probe (Global MLP, BF16)

```bash
... python -m icondino.probe.train_global_mlp_probe probe.mixed_precision=bf16
```

## Validation Status (Smoke)

Short GPU smoke passed (`Exit_status=0`):
- job: `207994.hopper-m-02`
- script: `scripts/pbs/smoke_amp_bf16_train_eval_probe.pbs`

Verified paths:
1. `train` (`train.mixed_precision=bf16`)
2. `run_eval` (`eval.mixed_precision=bf16`)
3. `global MLP probe train` (`probe.mixed_precision=bf16`)

## Notes / Limitations

- Existing checkpoints trained before the SSL-head redesign may require:
  - `model.heads.ssl_head_type=legacy_mlp`
  when running eval/probe (head shape compatibility).
- AMP improves GPU-side throughput, but end-to-end speedup may still be limited by HDF5/data pipeline bottlenecks.
