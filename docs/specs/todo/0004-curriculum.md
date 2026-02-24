3个数据集，从易到难为dataset linear, linear_5, cubic

1. 数据采样调度设计：累积式概率扩张 (Cumulative Probabilistic Pacing)
我们把整个训练看作是一个逐渐扩大信息容量（Information Capacity）的过程。每个数据集的数据量虽然一样，但在采样时，我们需要动态调整各个数据集被抽中的概率 $p_1(t), p_2(t), p_3(t)$。

推荐的步数规划与概率分布：
Phase 1: 奠基期 (前40% step)
- 采样概率：$p_1=100\%,\ p_2=0\%,\ p_3=0\%$。
- Insight：在表征学习初期，模型参数是随机的。100% 的简单数据（Dataset 1）能提供低方差、高一致性的梯度，帮助模型迅速收敛到一个良好的、低熵的局部极小值盆地（Basin），建立起“什么是物体、什么是背景”的基础概念。

Phase 2: 扩张期 (40% - 70% step)
- 采样概率：平滑过渡（早期可以快一点）。从 $p_1=100\%$ 逐渐演变为 $p_1=40\%,\ p_2=60\%$。可以通过指数衰减来计算。
- Insight：在40% 步，模型的基础流形已经稳固。此时开始混入 Dataset 2 的数据。注意，我们永远不抛弃 Dataset 1。保留 Dataset 1 相当于提供了一个正则化锚点（Anchor），防止模型在学习 Dataset 2 的复杂特征时导致基础表征坍塌。

Phase 3: 攻坚期 (70% - 100% step)
- 采样概率：继续平滑过渡。到最后时倾向于困难数据，如 $p_1=15\%,\ p_2=20\%,\ p_3=65\%$）。
- Insight：在最后阶段引入最难的数据集。此时模型已经具备了相当强的信息提取能力，难样本（Dataset 3）带来的高熵信号不再是破坏性的噪声，而是促使模型在流形边缘挖掘细粒度（Fine-grained）特征的动力。

2. 超参数的协同演进 (Hyperparameter Co-evolution)

针对这种 Curriculum 策略，你需要精心设计以下超参数：
- 学习率 (Learning Rate)：通常在10% 步进行 Linear Warmup。在40% 步和70%步（引入新分布的节点），学习率应当处于相对较高的平台期。千万不要在引入 Dataset 3 的时候让学习率已经衰减到接近 0，否则模型根本没有足够的能量（Energy）去跨越势垒学习新特征。建议使用较长平滑期的 Cosine Annealing，或者在加入新数据集的步数时稍微做一点 Warm Restarts。
- 教师动量 (Teacher Momentum - 针对类似 DINO 的自监督框架)：正如之前探讨的，正常情况下 Teacher 动量是从 0.996 慢慢向 1.0 靠拢。但在 加入新数据集引入更难的数据时，Teacher 面对的是 OOD（Out-of-Distribution）的数据，如果动量太高，Teacher 更新过慢，给出的伪标签会极度不准。Insight：在引入新数据集的初期，人为下调 Teacher 的动量，让 Teacher 能够稍微激进一点去吸收新数据的特征分布，然后再慢慢恢复 Cosine 退火。
- 锐化温度 ($\tau_t$)：warmup完成后保持在 0.07 左右即可。高难度数据自带高不确定性，较软的标签（较高的 $\tau_t$）允许学生网络去探索，而不是被错误的高置信度信号带偏.



## 3. 当前代码默认实现

3.1 Learning Rate Schedule（`optim.lr_schedule=curriculum_warm_restarts`）

基础参数（`configs/optim/adamw.yaml`）：
- `lr = 1e-4`
- 初始 warmup：`warmup_frac = 0.10`（总步数的 10%）
- phase 结束相对 LR：`phase_end_lr_ratios = [0.75, 0.55, 0.20]`
- curriculum 边界 warm restart 参数：
  - `restart_start_ratio = 0.35`
  - `restart_peak_ratio = 1.0`
  - `restart_warmup_frac = 0.10`
  - `restart_warmup_min_steps = 200`

具体规则：
- Phase 1（0%~40%）
  - 前 10% steps：`Linear Warmup`，`0 -> 1.0 * lr`
  - 后续：Phase 1 内 `Cosine Decay` 到 `0.75 * lr`
- Phase 2（40%~70%）
  - 在 40% 边界先做一次 `Warm Restart`：`0.35 * lr -> 1.0 * lr`
  - 然后在 Phase 2 内 `Cosine Decay` 到 `0.55 * lr`
- Phase 3（70%~100%）
  - 在 70% 边界再做一次 `Warm Restart`：`0.35 * lr -> 1.0 * lr`
  - 然后在 Phase 3 内 `Cosine Decay` 到 `0.20 * lr`

目的：
- 在引入 `linear_5` 和 `cubic` 时，LR 不会已经衰减到太低。
- 仍然保留 phase 内的平滑衰减用于收敛。

3.2 Teacher EMA / Momentum Schedule（`train.teacher_momentum_schedule=curriculum_dipped_cosine`）

基础参数（`configs/train/runtime.yaml`）：
- `teacher_momentum_base = 0.996`
- `teacher_momentum_final = 1.0`
- curriculum 边界临时下调到：`teacher_momentum_restart_value = 0.996`
- 恢复窗口长度默认：`max(3% * max_steps, 200)`
  - 来自 `teacher_momentum_restart_recover_frac = 0.03`
  - 与 `teacher_momentum_restart_recover_min_steps = 200`

具体规则：
- 全局基线：`0.996 -> 1.0` 的 `Cosine` 增长（标准 DINO 风格）
- 在 curriculum 边界（40%, 70%）：
  - teacher momentum 临时下调到 `0.996`
  - 在一个恢复窗口内，用 `Cosine` 回到该时刻应有的基线值

目的：
- 新数据分布引入时，让 teacher 更快适应，减少 teacher 过慢导致的伪标签滞后。
- 恢复后继续回到高动量轨道，保持稳定性。

3.3 Teacher Temperature（保持不变）

- `loss.teacher_temp_schedule = warmup_constant`
- warmup 到 `0.07` 后保持恒定


Curriculum (default in configs/data/weno_mixed_forward_curriculum.yaml):
-  phase1 [0%,40%]   : linear only
-  phase2 [40%,70%]  : smooth ramp [1,0,0] -> [0.4,0.6,0]
-  phase3 [70%,100%] : smooth ramp [0.4,0.6,0] -> [0.15,0.20,0.65]

For train.max_steps=40000, train.py resolves milestones to approximately:
-  step 1      : phase1 start (linear only)
-  step 16001  : phase2 ramp start
-  step 28001  : phase3 ramp start
Expected source-equivalent steps (roughly):
-  linear ~24960, linear_5 ~9045, cubic ~5995