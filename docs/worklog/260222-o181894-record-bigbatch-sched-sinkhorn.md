rec-bigA.o181894

## 实验摘要

- 模式：`record`（默认 `instance_level=record`）
- patch：Option A（`x_window8`）
- 目标：使用默认稳定化策略（EMA schedule / teacher temp warmup / Sinkhorn / many local views）+ 大 batch 重新训练

## 训练作业信息（o181894）

- train log: `rec-bigA.o181894`
- train job id: `181894.hopper-m-02`
- queue: `small`
- checkpoint dir: `/scratch/e1583532/nano_dino/checkpoints/record_bigbatch_sched_sinkhorn`
- expected latest checkpoint: `/scratch/e1583532/nano_dino/checkpoints/record_bigbatch_sched_sinkhorn/latest.pt`
- wandb run name: `record_bigbatch_bs3072_steps20000`

## 训练配置（关键项）

### 入口与 overrides

- command intent:
  - `python -m icondino.train.train`
  - `train.max_steps=20000`
  - `train.log_every=20`
  - `train.save_every_steps=1000`
  - `train.run_valid_smoke=false`
  - `train.checkpoint_dir=/scratch/e1583532/nano_dino/checkpoints/record_bigbatch_sched_sinkhorn`
  - `experiment.name=record_bigbatch_sched_sinkhorn`
  - `logging.run_name=record_bigbatch_bs3072_steps20000`

### 数据 / batch

- data config: `configs/data/weno_linear_forward.yaml`
- `instance_level = record`
- `demo_num = 5`, `quest_num = 1`
- `batch_size = 3072`（H200 probe: pass@3072, OOM@4096）
- `valid_batch_size = 1024`
- `num_workers = 8`
- `pin_memory = true`
- operator grouped sampling:
  - `enabled = true`
  - `group_by = eqn_id`
  - `records_per_operator = 2`

### Patch / Views

- patch config: `configs/patch/x_window8.yaml`
  - `window_size = 8`
  - `window_stride = 8`
- views config: `configs/views/dino_pde.yaml`
  - `global_views = 2`
  - `local_views = 8`（many local）
  - `local_x_points = 32`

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

- `o181894`（`batch_size=3072`）在 `step=1` 发生 CUDA OOM（H200，显存接近打满）
- 随后将 `record` 默认 `batch_size` 下调为 `2048` 并重提：
  - 新 train job id: `181898.hopper-m-02`
  - 新 checkpoint dir: `/scratch/e1583532/nano_dino/checkpoints/record_bigbatch_sched_sinkhorn_bs2048`
  - 新 wandb run: `record_bigbatch_bs2048_steps20000`（run id: `0fdjgcro`）
- 中途训练进度（wandb 抓取时）：
  - `step ≈ 19580`
  - 吞吐约 `0.4085 step/s`（约 `2.45 s/step`）
  - `episode_dino_loss`: `8.444 -> 2.33`
  - `patch_ibot_loss`: `8.228 -> 0.554`
  - `icon_sup_loss`: `0.949 -> 0.031`

## Eval 结果（后续写在这里）

- checkpoint:
  - `/scratch/e1583532/nano_dino/checkpoints/record_bigbatch_sched_sinkhorn_bs2048/latest.pt`
- eval job:
  - `184686.hopper-m-02`
  - log: `rec-bigA-eval.o184686`
  - wandb run: `record_bigbatch_bs2048_latest_eval-latest`（run id: `gn2a7wwu`）
- `valid_error_rmse`（`demo_num=0..5`）：
  - `demo_num=0 -> 0.737905`
  - `demo_num=1 -> 0.263915`
  - `demo_num=2 -> 0.160041`
  - `demo_num=3 -> 0.135347`
  - `demo_num=4 -> 0.125011`
  - `demo_num=5 -> 0.118410`
- 备注：
  - 相比旧版 `record` 实验（约 `0.57` RMSE）显著提升
  - 该次 eval 使用 `latest.pt`（提交时对应当时最新 checkpoint）
