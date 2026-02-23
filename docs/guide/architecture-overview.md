# Architecture Overview (DINO-style ICON for PDE)

这份文档面向两类读者：

- 刚加入项目、不了解上下文的新同事
- 没有聊天历史、需要直接接手代码的 AI agent

目标是把下面这些问题讲清楚：

- 我们到底在做什么任务
- HDF5 数据是什么结构
- 数据从 HDF5 到 backbone 前做了哪些处理
- 当前 backbone 长什么样、输入输出张量形状是什么
- `global/local view` 和 `mask` 各是什么意思
- 我们支持的两种“图片定义”分别是什么（固定 `f` 的两种设计）
- 关键代码和配置文件在哪里

## 1. 我们在做什么（高层）

我们在做一个把 `DINOv2 / iBOT` 风格自监督训练思路迁移到 PDE（守恒律）任务上的实验系统。

当前任务来自 `icon-tutorial` 的 1D scalar conservation law（WENO 数值数据）：

- 给定 `cond = (x, u(t, x))`
- 预测 `qoi = (x, u(t+s, x))`

我们希望模型同时学到：

- `episode` 层面的表征一致性（DINO-like，CLS/summary token 对齐）
- `patch` 层面的 masked 预测一致性（iBOT-like，masked patch 分布对齐）
- 任务本身的监督目标（预测 `quest_qoi`）

当前实现是 joint training（默认开启监督项）：

- `episode_dino_loss`
  - `8.444027`
- `operator_dino_loss`（可用时）
  - `8.433673`
- `patch_ibot_loss`
  - `8.228252`
- `icon_sup_loss`
  - `0.947227`

默认训练稳定化策略（当前默认配置，除非你显式 override）：

- `teacher EMA` 使用 `cosine` schedule（不是常数）
- `teacher temperature` 使用 `warmup` schedule（不是常数）
- teacher target 使用 `Sinkhorn-Knopp`（不是纯 centering）
- multi-view 使用 `2 global + many local`（不是只有少量 local）

各 loss 作用的 token 位置（简洁版）：

- `episode_dino_loss`
  - 作用在 `episode` 表征 token 上（默认 `shared_token_dual_heads` 时就是共享 `CLS` token）
  - teacher 用 `teacher_global` 的 `episode_logits`
  - student 用 `student_global`（跨 global view）和 `student_local` 的 `episode_logits`
- `operator_dino_loss`
  - 作用在 `operator` 表征 token 上（默认模式下与 `episode` 共用同一个 `CLS` token 表征，但走不同 head）
  - teacher 用某样本的 `teacher_global` `operator_logits`
  - student 用同组（同 `eqn_id`）其他样本的 `student_global` + `student_local` `operator_logits`
- `patch_ibot_loss`
  - 只作用在 `ibot_mask_global=True` 的 patch tokens 上（不是所有 patch）
  - 这些 patch 来自 `student_global`
  - teacher 对应位置来自未遮挡的 `teacher_global` patch logits
- `icon_sup_loss`
  - 只作用在 `quest_qoi` 对应的 patch 上（`supervise_mask=True` 的 patch）
  - 并且只在 patch 内有效点位置（`point_valid_mask=True`）计算
  - 当前实现只用 `student_global` 的第一个 global view（view index `0`）

对应代码：

- 训练元架构：`src/icondino/models/meta_arch.py`
- backbone：`src/icondino/models/icon/icon_model.py`
- loss helper：`src/icondino/losses/dino_ibot.py`

## 2. 术语表（先统一词汇）

这部分非常重要，因为很多误解都来自术语混用。

### 2.0 `instance_level`（训练实例定义：`record` vs `operator-image`）

这是当前最重要的一个配置开关（Hydra: `data.instance_level`）。

- `record` 模式（默认）
  - 一个训练样本 = 一个 HDF5 `record`（固定 `eqn_id` + 固定 `sid`） + 一次 `demo/quest` 采样
  - 也就是：同一个初值轨迹里抽若干 `(cond,qoi)` pairs 组成一个 episode
- `operator-image` 模式（`given f -> image`）
  - 一个训练样本 = 一个固定 `eqn_id`（固定 `f`）下的多个 `sid`
  - 当前实现里每个 `sid` 只采样 `1` 个 pair（`pairs_per_sid=1`）
  - 一个 `sid` 作为 quest，其余 `sid` 作为 demos

可以简单记成：

- `record` = “固定 `f` + 固定初值（一个 `sid`）的一张图”
- `operator-image` = “固定 `f`，多个初值（多个 `sid`）合成一张图”

### 2.1 `f` / operator / `eqn_id`

- `f`：守恒律里的 flux（例如线性特例里 `f(u)=cu`）
- `operator`：这里可以粗略理解为“同一个 PDE 规律”，在当前数据里可用 `param`（`a,b,c`）或 `eqn_id` 标识
- `eqn_id`：数据生成时给每组方程参数分配的编号

在当前 `data_weno_linear` 数据里（线性特例）：

- `a=0, b=0`
- `c` 不同 -> 不同 `f`
- 同一个 `eqn_id` 通常对应同一个 `param`（同一个 `f`）

### 2.2 `sid`（初值轨迹 ID）

- `sid` 表示同一个 `eqn_id` 下的不同初值条件（不同轨迹）
- 可以理解成“同一个 PDE 规律下，不同 initial condition 的样本”

### 2.3 `record`（HDF5 group）

- 一个 HDF5 group（如 `eid_900_sid_17`）就是一个 `record`
- 一个 `record` 固定了：
  - 一个 `eqn_id`（固定 `f`）
  - 一个 `sid`（固定初值轨迹）

### 2.4 `pair`

这里最容易误解。

`pair` 不是一个点 `(x,t,u)`。

当前实现中，一个 `pair` 是一对整条空间曲线（两个时刻）：

- `cond = (x, u(t, x))`
- `qoi  = (x, u(t+s, x))`

更贴近 HDF5 字段的说法：

- `cond_k` 存的是 `x`
- `cond_v` 存的是 `u(t,x)`
- `qoi_k` 存的是 `x`
- `qoi_v` 存的是 `u(t+s,x)`

### 2.5 `episode`

当前代码里一个 `episode` 是“送去做 view 增强之前”的任务实例。

在默认 `record` 模式下：

- 一个 `record` 中采样 `demo_num` 个 demo pairs + `1` 个 quest pair

在 `operator_image` 模式下（`given f -> image`）：

- 一个 `eqn_id`（固定 `f`）下，从多个 `sid` 各采样 `1` 个 pair
- 其中一个 `sid` 当 quest，其余 `sid` 当 demos

### 2.6 `view`

`view` 是 DINO 风格的数据视图（同一个实例的不同观察方式）。

- `global view`：保留实例主体信息（“大视图”）
- `local view`：保留实例的一部分（“小视图”）

当前实现遵循 DINOv2 的 teacher/student 思路：

- `teacher` 只看 `global views`
- `student` 看 `global views + local views`

### 2.7 `patch` / `token`

- `patch`：我们把曲线离散观测分块后的最小单元
- `token`：patch 经过 embedding 后送入 Transformer 的向量

当前支持两种 patch 粒度（本次文档重点）：

- Option A：`x-window patch`（默认）
- Option C：`whole-pair token`

## 3. HDF5 数据结构（从文件层到 record 层）

### 3.1 数据来源与写入逻辑（`icon-tutorial`）

上游 `icon-tutorial` 的 WENO 数据生成代码在：

- `third_party/icon_tutorial/src/datagen/generate.py`

关键点：

- `serialize_element(...)` 定义了每个 HDF5 record 写入哪些字段：`third_party/icon_tutorial/src/datagen/generate.py:18`
- `write_evolution_hdf5(...)` 把一条轨迹拆成很多 `(cond,qoi)` pairs 并写入 HDF5：`third_party/icon_tutorial/src/datagen/generate.py:42`
- 文件名后缀 `_1000` 之类来自 `i + 1`（生成到第几个 equation 的分片标记），不是 record 数：`third_party/icon_tutorial/src/datagen/generate.py:139`

### 3.2 示例文件：`train_consv_cubic_forward_stride200_1000.h5`

示例路径（cluster 上）：

- `/scratch/e1583532/data/data_weno_linear/train_consv_cubic_forward_stride200_1000.h5`

实测（当前数据）：

- 文件包含 `10000` 个 HDF5 groups（records）
- `100` 个不同的 `eqn_id`（这里是 `900..999`）
- 每个 `eqn_id` 下有 `100` 个 `sid`

所以这个文件的结构不是“100 个初值”这么简单，而是：

- `100` 个不同 `f`（operator）
- 每个 `f` 下 `100` 个初值（records）

### 3.3 每个 record 的字段与形状

HDF5 group 名示例：

- `eid_900_sid_0`

group 内字段（当前数据实测）：

- `equation`: 标量字符串（示例：`consv_cubic_eid900_sid0_fwd_..._200`）
- `param`: `(3,)`，即 `[a, b, c]`
- `cond_k`: `(100, 100, 1)`
- `cond_v`: `(100, 100, 1)`
- `qoi_k`: `(100, 100, 1)`
- `qoi_v`: `(100, 100, 1)`

含义（按维度）：

- 第 1 维 `100`：这个 record 里存了 `100` 个 `(cond,qoi)` pairs
- 第 2 维 `100`：空间网格点数（`x` 方向长度）
- 第 3 维 `1`：标量通道（`u` 是标量）

可以把它理解成：

- 一个 `record` = 一个固定 `f` + 一个固定初值轨迹 `sid`
- 里面保存了很多 `(t, t+s)` 的“曲线对”（pairs），而不是原始完整时间序列

### 3.4 我们如何从字符串里解析 metadata

当前代码会从 `equation` 字符串里解析：

- `eqn_id`
- `sid`
- `direction`（`fwd` / `bwd`）
- `data_time_stride`

对应代码：

- `parse_equation_metadata(...)`：`src/icondino/data/datasets/icon_prompts.py:372`
- `parse_group_name_metadata(...)`：`src/icondino/data/datasets/icon_prompts.py:384`

## 4. 两种“图片定义”设计（固定 `f` 的两种思路）

这部分是本项目讨论的核心。两种设计都已在代码中具备入口。

## 4.1 设计 A：`record` 模式（一个 record -> 一张图）

这是当前默认训练模式。

直观理解：

- 固定 `f`（由 `eqn_id/param` 隐含）
- 固定初值轨迹（一个 `sid`）
- 从这个 record 的许多 pairs 中抽取一个任务 episode
- 这个 episode 就是一张“图”

更准确地说：

- 一个实例不是“整个 HDF5 record 的全部 pairs”
- 而是“一个 HDF5 record + 一次 demo/quest 采样”

当前实现类：

- `IconPromptDataset`：`src/icondino/data/datasets/icon_prompts.py:28`

当前默认配置：

- `configs/data/weno_linear_forward.yaml`

record 模式采样逻辑（每次 `__getitem__`）：

1. 从 record 的 `n_pairs` 中随机打乱
2. 取 `sample_demo_num` 个候选 demo pairs
3. 保留前 `demo_num` 个作为实际 demos
4. 再取 `quest_num=1` 个作为 quest
5. 拼成一个 `episode`

关键代码：

- `src/icondino/data/datasets/icon_prompts.py:104`
- `src/icondino/data/datasets/icon_prompts.py:114`

这种设计的好处：

- 接近 ICON tutorial 的原始 episode 任务定义
- token 数可控
- 易于做 DINO 风格 `global/local view`

## 4.2 设计 B：`operator_image` 模式（`given f` -> 一张图）

这是为了验证你提出的想法而新增的实验模式。

直观理解：

- 固定一个 `f`（固定 `eqn_id`）
- 同一个 `eqn_id` 下有很多不同初值（很多 `sid`）
- 把这些不同 `sid` 的信息放到同一张“图”里

当前实现选择（先从简单版本开始）：

- `pairs_per_sid = 1`
- 即每个 `sid` 只随机采样 `1` 个 `(cond,qoi)` pair 进入这张图

当前实现类：

- `IconOperatorPromptDataset`：`src/icondino/data/datasets/icon_prompts.py:151`

配置入口：

- `configs/data/weno_linear_forward_operator_image_allsids.yaml`

当前逻辑（每次 `__getitem__`）：

1. 选择一个 `eqn_id`（dataset item）
2. 该 `eqn_id` 下拿到所有 `record_indices`（多个 `sid`）
3. 随机选一个 `sid` 作为 `quest`
4. 其余 `sid` 作为 `demos`（或按 `demo_num` 子采样）
5. 对每个选中的 `sid`，随机采样 `1` 个 pair
6. 拼成一个跨多个 `sid` 的 `episode`

关键代码：

- operator 分组索引建立：`src/icondino/data/datasets/icon_prompts.py:185`
- 选 quest/demo `sid`：`src/icondino/data/datasets/icon_prompts.py:257`
- 每个 `sid` 采样一个 pair：`src/icondino/data/datasets/icon_prompts.py:295`

这种设计的好处：

- 更接近“固定 `f` 对应一张图片”的直觉
- 把跨初值的 operator 信息提前放到单个实例里

当前限制（很重要）：

- 目前是 `pairs_per_sid=1`
- 如果以后想让每个 `sid` 放多个 pair（例如 `2/4/8`），需要扩展 dataset 逻辑

## 4.3 两种设计如何映射到 global/local view

### 在 `record` 模式下（默认）

- `global view`：
  - 同一个 episode 的全部 demos + quest
  - `x` 轴全范围（默认）
- `local view`（当前默认 `x_crop`）：
  - 同一个 episode
  - 只保留 `x` 的一个局部区间（例如 32 个点）

对应配置：

- `configs/views/dino_pde.yaml`

### 在 `operator_image` 模式下（`given f` -> image）

推荐使用 `demo_subset` 型 local view（当前已实现）：

- `global view`：
  - 同一个 `eqn_id` 下选中的全部 `sid`（一个 quest + 多个 demos）
  - 每个 `sid` 贡献一个 pair
- `local view`：
  - 保留同一 `eqn_id`
  - 只取 demo `sid` 的一个子集（例如 `32` 个 demos）
  - `x` 轴仍用全范围（不做 x-crop）

对应配置：

- `configs/views/dino_pde_sid_subset.yaml`

这和 DINOv2 的类比是：

- 同一“图像身份”（这里是同一个实例）
- teacher 看全局
- student 看全局和局部

## 5. Patch 粒度设计（Option A vs Option C）

当前文档重点覆盖两种方案。

## 5.1 Option A：`x-window patch`（默认）

定义：

- 一条曲线沿 `x` 轴按滑窗切分
- 每个 patch 包含一段连续 `x` 点（例如 8 个点）

当前默认配置：

- `configs/patch/x_window8.yaml`
  - `window_size: 8`
  - `window_stride: 8`（非重叠）

好处：

- 更细粒度 patch-level 监督（适合 iBOT-style mask）
- token 数比单点 token 少很多

## 5.2 Option C：`whole-pair token`

定义：

- 一个 pair（一整条曲线）只生成一个 patch/token

当前在代码中的实现方式（针对 `X=100` 数据）：

- `window_size=100`
- `window_stride=100`

对应配置：

- `configs/patch/whole_pair100.yaml`

注意：

- 这是“对当前数据网格长度 `X=100` 的实现”
- 如果以后数据空间长度不是 `100`，需要改这个配置（或做自适应实现）

## 6. 从 HDF5 到 backbone：完整预处理流水线（逐步）

这一节是最核心的工程说明。

## 6.1 第一步：索引 HDF5 文件与 groups

数据集类会先用 glob 找文件，然后遍历每个文件的 groups 建索引。

默认 `record` 模式：

- `IconPromptDataset.__init__`：`src/icondino/data/datasets/icon_prompts.py:31`

`given f -> image` 模式：

- `IconOperatorPromptDataset.__init__`：`src/icondino/data/datasets/icon_prompts.py:159`

这一步主要做：

- 过滤 `forward_only`
- 解析 `eqn_id/sid`
- 建立 record 索引（以及 operator 分组索引）

## 6.2 第二步：采样一个 episode（任务实例）

### `record` 模式

输出的 `episode` 字典包含这些字段（以数组形式）：

- `demo_cond_k`, `demo_cond_v`
- `demo_qoi_k`, `demo_qoi_v`
- `quest_cond_k`, `quest_cond_v`
- `quest_qoi_k`, `quest_qoi_v`
- `x_points`
- `metadata`

构造位置：

- `src/icondino/data/datasets/icon_prompts.py:114`

### `operator_image` 模式

输出字段名相同，但 demos 来自多个 `sid`，并额外记录：

- `metadata["demo_sids"]`
- `metadata["quest_sid"]`
- `metadata["n_records_in_operator"]`

构造位置：

- `src/icondino/data/datasets/icon_prompts.py:338`

## 6.3 第三步：构造 global/local views（`DataAugmentationICON`）

`episode` 会被送入 `DataAugmentationICON` 变成多个 views：

- `global_views`（默认 2 个）
- `local_views`（默认 2 个）

入口：

- `DataAugmentationICON.__call__`：`src/icondino/data/transforms/icon_views.py:68`

配置结构：

- `PatchConfig`：`src/icondino/data/transforms/icon_views.py:18`
- `ViewConfig`：`src/icondino/data/transforms/icon_views.py:24`

### 两种 local view 模式

1. `x_crop`（默认 record 模式）

- 局部 view 通过 `x` 区间裁剪产生
- 相关代码：`src/icondino/data/transforms/icon_views.py:75`

2. `demo_subset`（operator-image 模式推荐）

- 局部 view 通过选 demo `sid` 子集产生
- 相关代码：`src/icondino/data/transforms/icon_views.py:84`

### `quest_qoi` 的处理（很重要）

在构造 view 时，`quest_qoi` 的输入值会被置零，真实值保留在 target 中：

- 置零输入：`src/icondino/data/transforms/icon_views.py:174`
- `observed=False`：`src/icondino/data/transforms/icon_views.py:175`
- 保存 target：`src/icondino/data/transforms/icon_views.py:176`

这不是 iBOT mask，而是任务定义的一部分（“未来曲线是待预测目标”）。

## 6.4 第四步：patchify（把曲线切成 patch tokens）

实际切 patch 的函数是：

- `patchify_sequence(...)`：`src/icondino/data/transforms/icon_views.py:195`

输入（单条序列）：

- `x_seq`: `[X, Cx]`（当前 `Cx=1`）
- `value_seq`: `[X, Cv]`（当前 `Cv=1`）
- `role_id`, `slot_id`
- `window_size`, `window_stride`
- `observed`
- `target_seq`（仅 `quest_qoi` 需要）

输出（单条序列 patch 化后）包含：

- `coords`: `[Npatch, W, Cx]`
- `values`: `[Npatch, W, Cv]`
- `value_obs_mask`: `[Npatch, W]`
- `point_valid_mask`: `[Npatch, W]`
- `role_ids`: `[Npatch]`
- `slot_ids`: `[Npatch]`
- `x_patch_ids`: `[Npatch]`
- `target_values`: `[Npatch, W, Cv]`
- `supervise_mask`: `[Npatch]`
- `eligible_mask`: `[Npatch]`

字段含义（常被问到）：

- `point_valid_mask`：patch 边界不足时哪些位置是有效点
- `value_obs_mask`：该点的 `u` 是否对模型可见
- `supervise_mask`：这个 patch 是否有监督 target（主要用于 `quest_qoi`）
- `eligible_mask`：这个 patch 是否允许做 iBOT-style mask（主要用于已观测 patch）

多个序列（demo_cond/demo_qoi/quest_cond/quest_qoi）的 patch 会被拼接：

- `concat_patch_dicts(...)`：`src/icondino/data/transforms/icon_views.py:254`

## 6.5 第五步：collate（组 batch + 生成 iBOT mask）

DataLoader 的 `collate_fn` 是：

- `IconBatchCollator`：`src/icondino/data/collate.py:59`

它会做三件关键事情：

1. 把样本列表堆叠成 batch
2. 生成 iBOT patch mask（用于 `student_global`）
3. 组织 `teacher_global / student_global / student_local`

### 堆叠后的核心张量形状

经过 `_stack_views(...)` 后，view 级字段会变成：

- `coords`: `[B, V, N, W, Cx]`
- `values`: `[B, V, N, W, Cv]`
- `value_obs_mask`: `[B, V, N, W]`
- `point_valid_mask`: `[B, V, N, W]`
- `role_ids`: `[B, V, N]`
- `slot_ids`: `[B, V, N]`
- `x_patch_ids`: `[B, V, N]`
- `target_values`: `[B, V, N, W, Cv]`
- `supervise_mask`: `[B, V, N]`
- `eligible_mask`: `[B, V, N]`

实现位置：

- `_stack_views(...)`：`src/icondino/data/collate.py:9`

### iBOT mask 是怎么生成的

iBOT mask 的生成函数：

- `_build_ibot_mask(...)`：`src/icondino/data/collate.py:27`

当前默认配置（`configs/loss/joint_default.yaml`）：

- `patch_mask_ratio_min_max: [0.2, 0.4]`
- `patch_mask_sample_probability: 1.0`

含义：

- 对每个样本、每个 global view
- 在 `eligible_mask=True` 的 patch 中
- 随机抽取约 `20%~40%` 的 patch 做 mask

### iBOT mask 具体“遮掉了什么”

应用函数：

- `_apply_patch_value_mask(...)`：`src/icondino/data/collate.py:51`

会被 mask 的内容：

- `values`（patch 中的 `u` 值）
- `value_obs_mask`（对应位置改为 `False`）

不会被 mask 的内容：

- `coords`（`x`）
- `role_ids`
- `slot_ids`
- `x_patch_ids`
- 其他 metadata

这是一个关键设计：模型仍知道“在哪儿、是什么类型”，但看不到被遮掉位置的数值。

### 最终 batch 字典结构

`IconBatchCollator` 返回：

- `teacher_global`
- `student_global`
- `student_local`
- `ibot_mask_global`
- `metadata`

实现位置：

- `src/icondino/data/collate.py:94`

## 6.6 形状流图（shape trace，具体例子）

这一节给出两个“可落地”的具体例子，帮助你把抽象概念和真实张量形状对上。

约定（两例共用）：

- 当前数据空间长度 `X=100`
- 当前数据通道：
  - `coord_dim=1`（`x`）
  - `value_dim=1`（`u`）
- 全局视图数：`global_views=2`
- 局部视图数：`local_views=2`
- `quest_num=1`
- 所有形状都先写“单个样本”，再写 collate 后的 batch 形状

### 先给一个通用公式（建议记住）

设：

- `D = demo_num`
- 一条 view 中的序列条数 `S = 2D + 2`
  - `D` 条 `demo_cond`
  - `D` 条 `demo_qoi`
  - `1` 条 `quest_cond`
  - `1` 条 `quest_qoi`
- 每条序列 patch 化后得到 `P_seq` 个 patches

则该 view 的 patch token 数：

- `N = S * P_seq = (2D + 2) * P_seq`

对于当前两种 patch 粒度：

- Option A (`x_window8`): `P_seq = ceil(100 / 8) = 13`
- Option C (`whole_pair100`): `P_seq = 1`

注意：

- `P_seq=13` 是因为 `patchify_sequence(...)` 用的是 `range(0, x_len, window_stride)`，最后一个 patch 可以是“不满窗口”的 patch，并由 `point_valid_mask` 标记有效位：`src/icondino/data/transforms/icon_views.py:212`

### 例子 1：`record` 模式（`demo_num=5`，默认配置）

对应配置（默认）：

- `data=weno_linear_forward`（`demo_num=5`）
- `patch=x_window8`
- `views=dino_pde`（`local_view_mode=x_crop`, `local_x_points=32`）

#### 6.6.1 单个样本在 patchify 前的结构

一个 episode 包含的序列数：

- demos: `5` 个 pair -> `10` 条序列（`demo_cond + demo_qoi`）
- quest: `1` 个 pair -> `2` 条序列（`quest_cond + quest_qoi`）
- 合计 `S = 12` 条序列

每条序列原始 shape（patchify 前）：

- `x_seq`: `[100, 1]`
- `value_seq`: `[100, 1]`

#### 6.6.2 `global view`（Option A: `x_window8`）

每条序列 patch 数：

- `P_seq = 13`（starts = `0, 8, ..., 96`）

所以单个 `global view` 的 patch token 数：

- `N_global = 12 * 13 = 156`

单个 `global view`（未 collate）的关键字段形状：

- `coords`: `[156, 8, 1]`
- `values`: `[156, 8, 1]`
- `value_obs_mask`: `[156, 8]`
- `point_valid_mask`: `[156, 8]`
- `role_ids`: `[156]`
- `slot_ids`: `[156]`
- `x_patch_ids`: `[156]`
- `target_values`: `[156, 8, 1]`
- `supervise_mask`: `[156]`
- `eligible_mask`: `[156]`

其中 patch 的语义数量（有助于理解 mask 和监督）：

- `eligible_mask=True`（可做 iBOT mask）patch 数：
  - 已观测序列 = `demo_cond(5) + demo_qoi(5) + quest_cond(1)` = `11` 条
  - `11 * 13 = 143`
- `supervise_mask=True`（有监督 target）patch 数：
  - `quest_qoi` 1 条序列 -> `1 * 13 = 13`

#### 6.6.3 `local view`（Option A: `x_window8`，`x_crop`，`local_x_points=32`）

局部视图会先在 `x` 轴上裁一个长度为 `32` 的片段，再 patchify。

每条序列在 local view 的 patch 数：

- `P_seq_local = ceil(32 / 8) = 4`

所以单个 `local view` 的 patch token 数：

- `N_local = 12 * 4 = 48`

单个 `local view`（未 collate）的关键字段形状：

- `coords`: `[48, 8, 1]`
- `values`: `[48, 8, 1]`
- `...`（其余字段同上，token 维从 `156` 变为 `48`）

#### 6.6.4 collate 后（`batch_size=4`，训练默认）

训练默认 `record` 模式 batch size 是 `4`（`configs/data/weno_linear_forward.yaml`）。

collate 后：

- `teacher_global["coords"]`: `[4, 2, 156, 8, 1]`
- `student_global["coords"]`: `[4, 2, 156, 8, 1]`
- `student_local["coords"]`: `[4, 2, 48, 8, 1]`
- `ibot_mask_global`: `[4, 2, 156]`

送入 `IconModel.forward_views(...)` 时：

- `teacher_global` / `student_global` 的 `N=156, W=8`
- `student_local` 的 `N=48, W=8`

#### 6.6.5 同一个例子的 Option C（`whole_pair100`）

如果把 patch 改成 `whole_pair100`：

- `window_size=100`
- `window_stride=100`

那么：

- 每条序列 `P_seq = 1`
- `global view` token 数 `N_global = 12`
- `local view`（虽然是 x-crop 到 32 点）仍然 `P_seq_local = 1`
  - 只是这个 patch 里只有前 `32` 个点有效，剩余位置由 `point_valid_mask=False` 标出
- `local view` token 数 `N_local = 12`

collate 后（`batch_size=4`）：

- `teacher_global["coords"]`: `[4, 2, 12, 100, 1]`
- `student_local["coords"]`: `[4, 2, 12, 100, 1]`

这就是 Option C “token 很少但每个 token 很大”的直观体现。

### 例子 2：`operator-image` 模式（`demo_num=99`，`given f -> image`）

对应配置（你要求的实验模式）：

- `data=weno_linear_forward_operator_image_allsids`
- `views=dino_pde_sid_subset`（`local_view_mode=demo_subset`, `local_demo_num=32`）
- `patch=x_window8` 或 `patch=whole_pair100`

这里的实例语义是：

- 一个样本 = 一个固定 `eqn_id`（固定 `f`）
- 该 `eqn_id` 下多个 `sid`（不同初值）
- 当前实现每个 `sid` 随机取 `1` 个 pair（`pairs_per_sid=1`）

#### 6.6.6 单个样本在 patchify 前的结构（`demo_num=99`）

一个 episode 包含的序列数：

- demos: `99` 个 pair -> `198` 条序列（`demo_cond + demo_qoi`）
- quest: `1` 个 pair -> `2` 条序列（`quest_cond + quest_qoi`）
- 合计 `S = 200` 条序列

这也是为什么这个模式 token 数会明显更大。

#### 6.6.7 `global view`（Option A: `x_window8`）

每条序列 patch 数：

- `P_seq = 13`

所以单个 `global view` 的 token 数：

- `N_global = 200 * 13 = 2600`

单个 `global view`（未 collate）关键字段形状：

- `coords`: `[2600, 8, 1]`
- `values`: `[2600, 8, 1]`
- `role_ids`: `[2600]`
- `slot_ids`: `[2600]`
- ...

语义数量（有助于理解 iBOT/supervised）：

- `eligible_mask=True` patch 数：
  - 已观测序列 = `demo_cond(99) + demo_qoi(99) + quest_cond(1)` = `199` 条
  - `199 * 13 = 2587`
- `supervise_mask=True` patch 数：
  - `quest_qoi` 1 条序列 -> `13`

#### 6.6.8 `local view`（Option A: `x_window8`，`demo_subset`，`local_demo_num=32`）

这里 local view 不是裁 `x`，而是保留同一个 `f` 下的 demo 子集。

局部视图的序列数：

- demos: `32` 个 pair -> `64` 条序列
- quest: `1` 个 pair -> `2` 条序列
- 合计 `S_local = 66`

每条序列 patch 数仍然是：

- `P_seq_local = 13`（因为 `x` 仍是全长 100）

所以单个 `local view` token 数：

- `N_local = 66 * 13 = 858`

单个 `local view`（未 collate）关键字段形状：

- `coords`: `[858, 8, 1]`
- `values`: `[858, 8, 1]`
- ...

#### 6.6.9 collate 后（`batch_size=1`，operator-image 默认）

`operator-image` 默认 batch size 是 `1`（因为 token 数大）：

- `configs/data/weno_linear_forward_operator_image_allsids.yaml`

collate 后（Option A）：

- `teacher_global["coords"]`: `[1, 2, 2600, 8, 1]`
- `student_global["coords"]`: `[1, 2, 2600, 8, 1]`
- `student_local["coords"]`: `[1, 2, 858, 8, 1]`
- `ibot_mask_global`: `[1, 2, 2600]`

送入 backbone 后：

- `teacher_global` / `student_global` 的 `N=2600, W=8`
- `student_local` 的 `N=858, W=8`

这也是为什么这个模式计算显著更重。

#### 6.6.10 同一个例子的 Option C（`whole_pair100`）

如果在 `operator-image` 模式下切换成 Option C：

- `window_size=100`
- `window_stride=100`

则每条序列只有 `1` 个 patch：

- `global view` token 数：`N_global = 200`
- `local view` token 数：`N_local = 66`

collate 后（`batch_size=1`）：

- `teacher_global["coords"]`: `[1, 2, 200, 100, 1]`
- `student_global["coords"]`: `[1, 2, 200, 100, 1]`
- `student_local["coords"]`: `[1, 2, 66, 100, 1]`
- `ibot_mask_global`: `[1, 2, 200]`

这通常会：

- 大幅减少 token 数（有利于注意力计算）
- 但降低 patch-level 粒度（iBOT mask 更粗）

### 6.6.11 一眼看懂版（四种组合对比）

下面只列 `coords` 形状（最容易对齐直觉）：

| 模式 | patch | global 单 view (`[N,W,1]`) | local 单 view (`[N,W,1]`) | train collate `teacher_global["coords"]` |
|---|---|---:|---:|---:|
| `record`, `demo_num=5` | Option A `x_window8` | `[156, 8, 1]` | `[48, 8, 1]` | `[4, 2, 156, 8, 1]` |
| `record`, `demo_num=5` | Option C `whole_pair100` | `[12, 100, 1]` | `[12, 100, 1]` | `[4, 2, 12, 100, 1]` |
| `operator-image`, `demo_num=99` | Option A `x_window8` | `[2600, 8, 1]` | `[858, 8, 1]` | `[1, 2, 2600, 8, 1]` |
| `operator-image`, `demo_num=99` | Option C `whole_pair100` | `[200, 100, 1]` | `[66, 100, 1]` | `[1, 2, 200, 100, 1]` |

如果你在 debug 时遇到 shape 对不上，优先检查这三个配置是否匹配：

- `data.demo_num`
- `patch.window_size / patch.window_stride`
- `views.local_view_mode` 与 `views.local_x_points` 或 `views.local_demo_num`

## 7. Backbone 设计（不是图像 ViT，而是 typed patch Transformer）

当前 backbone 不是 DINOv2 原生图像 patch embed + ViT。

我们用的是一个面向 PDE patch token 的 Transformer：

- `IconModel`：`src/icondino/models/icon/icon_model.py:34`

## 7.1 输入是什么形状

`IconModel.forward_views(...)` 期望 view batch 形状是：

- `coords`: `[B, V, N, W, C]`

代码里有显式检查：

- `src/icondino/models/icon/icon_model.py:128`

其中：

- `B`: batch size
- `V`: 视图数（global 或 local）
- `N`: patch token 数（不同 patch 方案会变）
- `W`: patch 内点数（例如 8 或 100）
- `C`: 坐标通道（当前 `1`）

## 7.2 patch 内每个点的 feature 组成

当前每个 patch 内点的 feature 是：

- `x`
- `u`
- `observed_mask`
- `valid_mask`

代码：

- 注释说明：`src/icondino/models/icon/icon_model.py:52`
- 拼接实现：`src/icondino/models/icon/icon_model.py:134`

所以单点 feature 维度是：

- `coord_dim + value_dim + 2`

当前默认 `coord_dim=1`, `value_dim=1`，所以单点 feature = `4` 维。

## 7.3 linear embedding（patch projection）

patch 内点特征会先 flatten，再做线性投影：

1. patch 内点特征拼接后得到 `patch_feat`：`[B, V, N, W * point_feature_dim]`
2. 通过 `self.patch_proj = nn.Linear(...)` 投影到 `d_model`

实现位置：

- `patch_proj` 定义：`src/icondino/models/icon/icon_model.py:56`
- reshape + 投影：`src/icondino/models/icon/icon_model.py:143`

这就是当前实现里的 “linear embedding”。

## 7.4 位置与类型信息（PE / embeddings）

当前实现不是经典 ViT 那种单一 absolute sinusoidal PE，而是多种 embedding 相加：

1. `role_emb`

- 区分 `demo_cond / demo_qoi / quest_cond / quest_qoi`
- 定义：`src/icondino/models/icon/icon_model.py:57`

2. `slot_emb`

- 区分第几个 demo 槽位（以及 quest 槽位）
- 定义：`src/icondino/models/icon/icon_model.py:58`

3. `x_patch_emb`

- patch 在 `x` 轴上的位置 ID（`x_patch_ids`）
- 定义：`src/icondino/models/icon/icon_model.py:60`

4. `stride_mlp`（可选，默认开）

- 把 `data_time_stride`（例如 200）映射成 embedding 再加到所有 tokens
- 定义：`src/icondino/models/icon/icon_model.py:62`
- 加到 token 上：`src/icondino/models/icon/icon_model.py:148`

这套设计的动机是：

- 坐标和值来自观测数据本身
- `role/slot/x_patch/stride` 提供结构化上下文

## 7.5 CLS 设计（两种模式）

当前代码支持两种 hierarchy 模式（可配置）：

- `shared_token_dual_heads`
- `dual_tokens`

配置位置：

- `configs/model/patch_transformer_small.yaml`

### 当前默认：`shared_token_dual_heads`

特点：

- backbone 里只放一个共享 CLS token
- `episode` 和 `operator` 两个 head 共用同一个表示

代码位置：

- 选择逻辑：`src/icondino/models/icon/icon_model.py:75`
- 共享 CLS 参数：`src/icondino/models/icon/icon_model.py:76`

### 备选：`dual_tokens`

特点：

- backbone 内部放两个 CLS tokens：
  - `cls_episode`
  - `cls_operator`
- 两种语义在 backbone 内部就尝试分离

代码位置：

- `src/icondino/models/icon/icon_model.py:82`

## 7.6 Transformer 主干与 heads

主干是 `nn.TransformerEncoder`：

- 定义：`src/icondino/models/icon/icon_model.py:91`
- 实际 encoder：`src/icondino/models/icon/icon_model.py:100`

输出后会接多个 heads：

- `episode_head`
- `operator_head`
- `patch_head`
- `quest_head`

定义位置：

- `src/icondino/models/icon/icon_model.py:105`

`quest_head` 的作用：

- 直接从 patch token 预测 `quest_qoi` 的 patch 值
- 输出会 reshape 成 `[B, V, N, W, value_dim]`

实现位置：

- `src/icondino/models/icon/icon_model.py:183`

## 7.7 `IconModel.forward_views(...)` 的输出

返回一个 `ForwardOutputs`（dataclass）：

- `patch_tokens`
- `episode_repr`
- `operator_repr`
- `episode_logits`
- `operator_logits`
- `patch_logits`
- `quest_patch_pred`

定义：

- `src/icondino/models/icon/icon_model.py:23`

## 8. 训练元架构（teacher/student + DINO/iBOT + supervised）

训练主入口构建的是：

- `IconMetaArch`：`src/icondino/models/meta_arch.py:26`

它内部包含两个相同结构的 `IconModel`：

- `student`
- `teacher`（EMA 更新）

初始化与冻结 teacher：

- `src/icondino/models/meta_arch.py:36`
- `src/icondino/models/meta_arch.py:39`

teacher EMA 更新：

- `update_teacher(...)`：`src/icondino/models/meta_arch.py:61`

## 8.1 损失项组成（当前默认 joint training）

`compute_losses(...)` 会计算 4 个损失：

1. `episode_dino_loss`

- DINO-like 全局/局部 view 对齐（episode head）
- 实现：`src/icondino/models/meta_arch.py:84`

2. `operator_dino_loss`

- 同 operator（同 `eqn_id`）样本之间的 DINO-style 对齐（operator head）
- 实现：`src/icondino/models/meta_arch.py:95`
- 细节函数：`src/icondino/models/meta_arch.py:170`

3. `patch_ibot_loss`

- iBOT-style masked patch distillation（patch head）
- 实现：`src/icondino/models/meta_arch.py:110`
- 细节函数：`src/icondino/models/meta_arch.py:212`

4. `icon_sup_loss`

- `quest_qoi` 的监督 MSE（默认开启）
- 实现：`src/icondino/models/meta_arch.py:121`
- 细节函数：`src/icondino/models/meta_arch.py:229`

默认权重配置：

- `configs/loss/joint_default.yaml`

## 8.2 DINO/iBOT 的关键 trick（当前已用）

当前实现已包含：

- teacher/student temperature（sharpening）
- teacher target 构造可选 `centering`（EMA center）或 `sinkhorn_knopp`（默认配置当前使用 `sinkhorn_knopp`）
- teacher EMA

对应实现：

- `teacher_probs_with_center(...)`：`src/icondino/losses/dino_ibot.py:7`
- `student_log_probs(...)`：`src/icondino/losses/dino_ibot.py:15`
- `cross_entropy_from_probs(...)`：`src/icondino/losses/dino_ibot.py:19`
- `update_center_ema(...)`：`src/icondino/losses/dino_ibot.py:23`

说明：

- 这是 DINOv2 思路的“核心版”
- 不是 1:1 复刻 DINOv2 全部工程优化（例如更复杂的 mask packing / Sinkhorn / FSDP 等）

## 8.3 一个重要 caveat：`operator_image` + `batch_size=1`

在 `operator_image` 模式的默认配置里：

- `batch_size: 1`（为了控制 token 数）

这会导致一个现象：

- `operator_dino_loss` 依赖 batch 内“同 operator 的其他样本”作为 positives
- 当 `batch_size=1` 时，没有跨样本 positive
- 所以这项 loss 会变成 `0`

代码可以看出它需要 `group_keys` 匹配正样本：

- `src/icondino/models/meta_arch.py:192`

如果你想让 `operator_dino_loss` 在 `operator_image` 模式下也生效，需要后续设计新的“组内对齐目标”（例如在单实例内部按 `sid` 子集做 operator-level target）。

## 9. Eval 是怎么做的（和训练有什么不同）

评估入口：

- `src/icondino/eval/run_eval.py`

默认策略是 `demo_num` sweep：

- 从 `0` 到 `cfg.eval.demo_num_max`
- 逐个计算 `valid_error_rmse`

相关代码：

- sweep 循环：`src/icondino/eval/run_eval.py:129`
- 打印结果：`src/icondino/eval/run_eval.py:133`

## 9.1 eval 阶段与训练阶段的关键差异

eval loader 构建时会做这些调整：

- `num_workers=0`（简化 HDF5 eval）
- `global/local` noise 关闭
- `patch_mask_sample_probability=0.0`（不做 iBOT mask）

代码位置：

- `src/icondino/eval/run_eval.py:28`
- `src/icondino/eval/run_eval.py:31`
- `src/icondino/eval/run_eval.py:44`

## 9.2 当前评估 metric 的定义

当前输出的是：

- `valid_error_rmse`

计算方式：

- 对 `quest_qoi` 目标 patch 的预测值和真实值做 RMSE
- 只在有效点（`point_valid_mask`）上统计

代码位置：

- 评估主函数：`src/icondino/eval/run_eval.py:85`
- patch-space 解码（当前直接在 patch 空间统计）：`src/icondino/eval/run_eval.py:59`
- 实际 RMSE 聚合：`src/icondino/eval/run_eval.py:98`

说明：

- 任务语义与 ICON tutorial 一致（给 `cond` 预测 `qoi`）
- 但当前实现是 patch-space 汇总 RMSE（不是做完整 sequence 重建后再按序列算）

## 10. 配置系统（Hydra）与如何切换实验模式

训练总配置入口：

- `configs/icondino_train.yaml`

评估总配置入口：

- `configs/icondino_eval.yaml`

它们通过 Hydra `defaults` 组合多个子配置：

- `data`
- `patch`
- `views`
- `model`
- `loss`
- `logging`
- `optim`
- `train`

## 10.1 默认模式（record-level image）

默认配置组合：

- `data=weno_linear_forward`
- `patch=x_window8`
- `views=dino_pde`
- `model=patch_transformer_small`
- `loss=joint_default`

运行命令（本地）：

```bash
bash scripts/local/train.sh
bash scripts/local/eval.sh eval.checkpoint_path=/scratch/e1583532/nano_dino/checkpoints/icondino/latest.pt
```

## 10.2 `given f -> image` 模式（operator-image）

Option A（`x-window patch`）：

```bash
bash scripts/local/train.sh \
  data=weno_linear_forward_operator_image_allsids \
  views=dino_pde_sid_subset \
  patch=x_window8
```

Option C（`whole-pair token`）：

```bash
bash scripts/local/train.sh \
  data=weno_linear_forward_operator_image_allsids \
  views=dino_pde_sid_subset \
  patch=whole_pair100
```

对应脚本入口：

- 本地 train：`scripts/local/train.sh`
- 本地 eval：`scripts/local/eval.sh`
- PBS train/eval：`scripts/pbs/train.pbs`
- PBS train+eval：`scripts/pbs/train_eval.pbs`

## 10.3 最常改的配置项（建议先看）

### 数据相关

- `configs/data/weno_linear_forward.yaml`
- `configs/data/weno_linear_forward_operator_image_allsids.yaml`

重点字段：

- `instance_level`：`record` / `operator_image`
- `demo_num`
- `sample_demo_num`
- `batch_size`, `valid_batch_size`
- `max_records_per_operator`

### patch / view 相关

- `configs/patch/x_window8.yaml`
- `configs/patch/whole_pair100.yaml`
- `configs/views/dino_pde.yaml`
- `configs/views/dino_pde_sid_subset.yaml`

重点字段：

- `window_size`
- `window_stride`
- `local_view_mode`
- `local_demo_num`
- `local_x_points`

### 模型相关

- `configs/model/patch_transformer_small.yaml`

重点字段：

- `hierarchy_mode`
- `d_model`
- `n_heads`
- `n_layers`
- `heads.*_prototypes`

### loss 相关

- `configs/loss/joint_default.yaml`

重点字段：

- `use_icon_supervised`
- `episode_dino_weight`
- `operator_dino_weight`
- `patch_ibot_weight`
- `icon_sup_weight`
- `patch_mask_ratio_min_max`

## 11. 代码地图（新同事/AI 接手建议阅读顺序）

如果你是第一次接手，建议按这个顺序读：

1. 数据与 view 生成

- `src/icondino/data/datasets/icon_prompts.py`
- `src/icondino/data/transforms/icon_views.py`
- `src/icondino/data/collate.py`

2. 模型与损失

- `src/icondino/models/icon/icon_model.py`
- `src/icondino/models/meta_arch.py`
- `src/icondino/losses/dino_ibot.py`

3. 训练/评估入口

- `src/icondino/train/build.py`
- `src/icondino/train/train.py`
- `src/icondino/eval/run_eval.py`

4. 配置与运行脚本

- `configs/icondino_train.yaml`
- `configs/icondino_eval.yaml`
- `scripts/local/train.sh`
- `scripts/local/eval.sh`
- `scripts/pbs/train.pbs`
- `scripts/pbs/eval.pbs`

5. 上游数据格式来源（需要追根溯源时）

- `third_party/icon_tutorial/src/datagen/generate.py`

## 12. 常见误解与踩坑提醒

### 12.1 “pair 是单点吗？”

不是。`pair` 是一对整条空间曲线（`cond` 和 `qoi`）。

### 12.2 “`quest_qoi` 的隐藏”和“iBOT mask”是一回事吗？

不是。

- `quest_qoi` 置零：任务定义（未来曲线作为目标）
- iBOT mask：额外 SSL 技巧，只遮一部分已观测 patch 的 `u`

### 12.3 `data_time_stride` 和 `patch.window_stride` 是一个东西吗？

不是。

- `data_time_stride`：数据里 `t -> t+s` 的时间间隔（例如 200）
- `patch.window_stride`：沿 `x` 轴切 patch 时窗口前进几格

### 12.4 `operator_group_sampling` 在 `operator_image` 模式下还会生效吗？

不会。因为 `operator_image` 模式下 dataset item 本身已经是按 operator 组织的实例。

实现里会自动关闭额外 grouped sampling：

- `src/icondino/train/build.py:29`

### 12.5 当前实现支持 backward / `(t,x)` 输入吗？

Phase-1 暂不支持。

当前约束：

- `forward_only = true`（默认）
- `kfeat = x`

相关检查：

- `src/icondino/data/datasets/icon_prompts.py:38`
- `src/icondino/data/datasets/icon_prompts.py:46`
- `src/icondino/data/datasets/icon_prompts.py:166`
- `src/icondino/data/datasets/icon_prompts.py:167`

## 13. 一句话总结（方便快速交接）

当前 `nano_dino` 是一个“用 typed patch Transformer 处理 PDE 曲线观测，并用 DINO/iBOT + ICON supervised 联合训练”的实验框架；它已经支持两种实例定义：

- `record-level image`（一个 record + 一次 demo/quest 采样）
- `operator-image / given f -> image`（一个 `eqn_id` + 多个 `sid`，当前 `pairs_per_sid=1`）

如果你要继续扩展，最优先会动到的地方通常是：

- `src/icondino/data/datasets/icon_prompts.py`（实例定义/采样）
- `src/icondino/data/transforms/icon_views.py`（view 与 patch）
- `src/icondino/models/icon/icon_model.py`（backbone / embeddings）
- `src/icondino/models/meta_arch.py`（loss 组合与 teacher-student 逻辑）
