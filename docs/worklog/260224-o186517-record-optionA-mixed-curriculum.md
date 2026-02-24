rec-mixA-cur.o186517
三个数据集。

## 实验摘要

- 模式：`record`（`instance_level=record`）
- patch：Option A（`x_window8`）
- 数据：mixed forward-only curriculum（`linear + linear_5 + cubic`）
- checkpoint：`/scratch/e1583532/nano_dino/checkpoints/record_optionA_mixed_curriculum_bs2048_steps40000/latest.pt`

## 训练作业信息（o186517）

- train job id: `186517.hopper-m-02`
- train log: `rec-mixA-cur.o186517`
- queue: `small`
- walltime used: `24:23:07`
- checkpoint dir: `/scratch/e1583532/nano_dino/checkpoints/record_optionA_mixed_curriculum_bs2048_steps40000`
- final checkpoint: `step_0040000.pt` / `latest.pt`
- wandb run:
  - name: `record_optionA_mixed_curriculum_bs2048_steps40000`
  - run id: `yosa1phw`
  - URL: `https://wandb.ai/scaling-group/nano_dino/runs/yosa1phw`

## 训练末状态（step=40000）

- `episode_dino_loss = 2.049993`
- `operator_dino_loss = 6.238329`
- `patch_ibot_loss = 0.691086`
- `icon_sup_loss = 0.038077`
- `total_loss = 4.338738`
- `teacher_temp = 0.070000`
- `teacher_momentum = 1.000000`

## Eval 作业信息（o195082）

- eval job id: `195082.hopper-m-02`
- eval log: `rec-mixA-eval.o195082`
- queue: `small`
- walltime used: `00:01:36`
- wandb run:
  - name: `record_optionA_mixed_curriculum_eval_latest-latest`
  - run id: `9vggataq`
  - URL: `https://wandb.ai/scaling-group/nano_dino/runs/9vggataq`

## Eval 结果（RMSE, demo sweep）

说明：
- 指标是 `RMSE`（不是 accuracy，越低越好）
- 协议：`icon_tutorial_aligned`（固定样本做 `demo_num=0..5` sweep）
- 数据：mixed valid split（按 source 分开统计）

### Overall（混合 valid）

- `demo_num=0 -> 0.821212`
- `demo_num=1 -> 0.318958`
- `demo_num=2 -> 0.214020`
- `demo_num=3 -> 0.181258`
- `demo_num=4 -> 0.169668`
- `demo_num=5 -> 0.163943`
- zero baseline（all demos）: `0.908228`

### By Source: linear

- zero baseline（all demos）: `0.961244`
- `demo_num=0 -> 0.851265`
- `demo_num=1 -> 0.198052`
- `demo_num=2 -> 0.117736`
- `demo_num=3 -> 0.097517`
- `demo_num=4 -> 0.090606`
- `demo_num=5 -> 0.087462`

### By Source: linear_5

- zero baseline（all demos）: `0.961231`
- `demo_num=0 -> 1.015381`
- `demo_num=1 -> 0.446452`
- `demo_num=2 -> 0.259028`
- `demo_num=3 -> 0.198719`
- `demo_num=4 -> 0.172345`
- `demo_num=5 -> 0.161854`

### By Source: cubic

- zero baseline（all demos）: `0.791631`
- `demo_num=0 -> 0.517223`
- `demo_num=1 -> 0.258185`
- `demo_num=2 -> 0.237605`
- `demo_num=3 -> 0.222631`
- `demo_num=4 -> 0.220113`
- `demo_num=5 -> 0.216300`

## 简要结论

- `linear` 学得最好，demo 增加后 RMSE 显著下降。
- `linear_5` 次之，`demo_num=0` 略差于 zero baseline，但有 demos 后明显改善。
- `cubic` 最难，仍有 in-context 改善，但在 `demo_num>=2` 后进入较明显平台期。
- `operator_dino_loss` 在 train/eval 中仍接近 `ln(512)`，operator 分支尚未学好。
