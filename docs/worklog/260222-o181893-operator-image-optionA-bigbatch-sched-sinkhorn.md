opimgA-big.o181893

## 实验摘要

- 模式：`operator-image`（`given f -> image`）
- patch：Option A（`x_window8`）
- 目标：使用默认稳定化策略（EMA schedule / teacher temp warmup / Sinkhorn / many local views）+ 大 batch 重新训练

## 训练作业信息（o181893）

- train log: `opimgA-big.o181893`
- train job id: `181893.hopper-m-02`
- queue: `small`
- checkpoint dir: `/scratch/e1583532/nano_dino/checkpoints/opimgA_bigbatch_sched_sinkhorn`
- expected latest checkpoint: `/scratch/e1583532/nano_dino/checkpoints/opimgA_bigbatch_sched_sinkhorn/latest.pt`
- wandb run name: `opimgA_bigbatch_bs192_steps20000`

## 训练配置（关键项）

### 入口与 overrides

- command intent:
  - `python -m icondino.train.train`
  - `data=weno_linear_forward_operator_image_allsids`
  - `views=dino_pde_sid_subset`
  - `patch=x_window8`
  - `train.max_steps=20000`
  - `train.log_every=20`
  - `train.save_every_steps=1000`
  - `train.run_valid_smoke=false`
  - `train.checkpoint_dir=/scratch/e1583532/nano_dino/checkpoints/opimgA_bigbatch_sched_sinkhorn`
  - `experiment.name=opimgA_bigbatch_sched_sinkhorn`
  - `logging.run_name=opimgA_bigbatch_bs192_steps20000`

### 数据 / batch

- data config: `configs/data/weno_linear_forward_operator_image_allsids.yaml`
- `instance_level = operator_image`
- `demo_num = 99`, `sample_demo_num = 99`, `quest_num = 1`
- `pairs_per_sid = 1`（当前实现语义：每个 `sid` 抽 1 个 pair）
- `batch_size = 192`（H200 probe: pass@192, OOM@256）
- `valid_batch_size = 64`
- `num_workers = 4`
- `pin_memory = true`
- `operator_group_sampling.enabled = false`（dataset item 已按 operator 聚合）

### Patch / Views

- patch config: `configs/patch/x_window8.yaml`
  - `window_size = 8`
  - `window_stride = 8`
- views config: `configs/views/dino_pde_sid_subset.yaml`
  - `global_views = 2`
  - `local_views = 4`（many local）
  - `local_view_mode = demo_subset`
  - `local_demo_num = 32`

### 模型

- model config: `configs/model/patch_transformer_small.yaml`
- `hierarchy_mode = shared_token_dual_heads`
- transformer backbone:
  - `d_model = 192`
  - `n_heads = 6`
  - `n_layers = 4`

### Loss / Teacher target（默认稳定化策略）

- loss config: `configs/loss/joint_default.yaml`
- `teacher_target_mode = sinkhorn_knopp`
- `sinkhorn_iterations = 3`
- `teacher_temp_schedule = warmup_constant`
- `teacher_temp_warmup_start = 0.04`
- `teacher_temp_warmup_end = 0.07`
- `teacher_temp_warmup_steps = 1000`
- `teacher_temp = 0.07`
- `student_temp = 0.1`
- `use_icon_supervised = true`

### Teacher EMA schedule

- train config: `configs/train/runtime.yaml`
- `teacher_momentum_schedule = cosine`
- `teacher_momentum_base = 0.996`
- `teacher_momentum_final = 1.0`

## 训练过程记录（待补充）

- 状态：运行中（`181893.hopper-m-02`）
- 中途训练进度（wandb 抓取时）：
  - `step ≈ 2740`
  - 吞吐约 `0.0568 step/s`（约 `17.61 s/step`）
  - `episode_dino_loss`: `7.57 -> 6.24`（基本停在高位）
  - `patch_ibot_loss`: `8.70 -> 3.24`
  - `icon_sup_loss`: `1.02 -> 0.31`
- 速度慢的主要原因（当前判断）：
  - `operator-image + x_window8` 使单样本序列长度远大于 `record` 模式
  - global view token 数约 `2600`（`record` 约 `156`）
  - Transformer attention 复杂度近似按序列长度平方增长，因此 wall-clock 速度显著下降

## Eval 结果（后续写在这里）

- checkpoint:
  - `/scratch/e1583532/nano_dino/checkpoints/opimgA_bigbatch_sched_sinkhorn/latest.pt`
- 待补充：
  - eval job id / log
  - `demo_num` sweep 结果
  - 与旧版 `operator-image Option A` 实验对比
