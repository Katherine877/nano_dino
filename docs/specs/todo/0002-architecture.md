# 0002 Architecture (DINOv2-style ICON for Conservation Laws)

## Status

Draft (discussion summary, no code changes yet)

## Goal

Design a DINOv2-style training framework for ICON-like in-context PDE solving on conservation-law data, while keeping interfaces flexible for future PDE families and modalities.

This spec summarizes the currently agreed model design direction before implementation.

## Scope (Phase 1)

- Task family: 1D conservation laws
- Dataset source (current): `/scratch/e1583532/data/data_weno_linear/`
- Data split used first: `forward` only (not `backward`)
- Training mode: joint training by default (`SSL + ICON supervised`)
- Flexibility requirement: future support for other conservation laws and possibly other modalities
- Config management requirement (implementation phase): use Hydra-managed YAML configs
- Phase-1 default hierarchical CLS mode: `shared_token_dual_heads`

## Confirmed Facts About Current Data (data_weno_linear)

The current dataset directory name is `data_weno_linear`, but files are still named with `consv_cubic` because they are generated from the cubic-flux template with a linear special case.

- HDF5 record fields:
  - `equation`
  - `param`
  - `cond_k`, `cond_v`
  - `qoi_k`, `qoi_v`
- Typical shapes in current dataset:
  - `param`: `(3,)`
  - `cond_k`, `cond_v`, `qoi_k`, `qoi_v`: `(100, 100, 1)`
- Meaning:
  - first dimension (`100`): sampled/shuffled condition-QOI pairs
  - second dimension (`100`): spatial grid points
  - last dimension (`1`): scalar value channel
- Linear special case:
  - `param = [a, b, c]`
  - current data has `a = 0`, `b = 0`, `c != 0` (linear flux `f(u)=cu`)
- Current dataset includes both `forward` and `backward` files, but Phase 1 uses `forward` only.

## Core Analogy to DINOv2 (Refined)

Initial idea (useful intuition):
- one image <-> one PDE instance
- one patch <-> one group of observations

Refined version (agreed, more stable):
- one DINO "instance" (for view augmentation) <-> one episode:
  - one HDF5 record + one demo/quest sampling (or one view derived from that sampled episode)
- one patch <-> one contiguous x-window of observations (window size like `4/8/16`)

This avoids overloading "instance" with operator-level identity and makes view construction much cleaner.

## Two Levels of Identity (Agreed)

We explicitly distinguish two levels:

1. Episode-level identity (primary DINO-style view identity)
- Same HDF5 record / same sampled episode
- Different views are created by observation subsetting/cropping/masking choices

2. Operator-level identity (higher-level grouping)
- Same PDE operator / same flux parameters (`param`, especially `c` in current linear data)
- Different trajectories (`sid`) and different sampled episodes can belong to the same operator group

This supports future "hierarchical CLS" objectives.

## Patch Granularity (Explanation + Current Choice)

You asked what the three options meant. Here is the intended meaning:

### Option A: x-window patch (recommended, current choice)

One patch = a contiguous window on the x-grid, for example 4/8/16 neighboring spatial points from one observation sequence.

Example:
- patch contains `[(x_10,u_10), (x_11,u_11), ..., (x_17,u_17)]`

Pros:
- Closest analogue to image patches (local structure)
- Good tradeoff between token count and local detail
- Easy to define patch masking (mask patch values only)

Cons:
- Requires patchization logic (windowing/stride choices)

### Option B: single-point token

One token = one observation point, e.g. `(x_i,u_i)` or `(t_i,x_i,u_i)`.

Pros:
- Most flexible and general
- Naturally supports irregular samples

Cons:
- Token count can become very large
- Harder to train efficiently at first
- Less direct analogue to iBOT patch masking

### Option C: whole-pair token

One token = an entire observation sequence (e.g. one full `cond` or `qoi` curve over x).

Pros:
- Very small token count
- Simple implementation

Cons:
- Too coarse for patch-level masking/distillation
- Loses local structure, weak fit for iBOT-style objective

### Agreed Phase-1 choice

- Use Option A (x-window patch)
- Default patch window size = `8`
- Default patch window stride = `8` (non-overlapping windows)
- Keep patch window size configurable in Hydra YAML (e.g. `4/8/16`)
- Keep patch stride configurable in Hydra YAML
- Keep interface generic so later we can swap in single-point tokens or spatiotemporal windows

## What "param can be used for sampling/grouping but not model input" Means

Agreed interpretation:

- `param` (e.g. current linear data's `c`) is allowed to be used by the dataloader/sampler to:
  - group samples from the same operator
  - construct positive pairs for operator-level objectives
  - build balanced batches across parameter ranges
- `param` is NOT fed into the model input tokens/features in Phase 1

Why:
- We want the model to infer operator properties from observation data (ICON-style in-context behavior), not from an explicit coefficient shortcut.
- At the same time, training infrastructure can still use `param` as metadata to create better positive pair structure.

## Input Representation (Agreed Direction)

Do not force the PDE data into an image tensor.

Instead, define a generic observation-token/patch interface with typed metadata.

Each patch token should be derived from observations and may include:
- coordinates:
  - current phase: `x`
  - future phases: `(t, x)` or other coordinates
- observed values:
  - `u` (maskable)
- role/type metadata:
  - `demo_cond`, `demo_qoi`, `quest_cond`, `quest_qoi`
- task metadata (as embeddings, not raw scalar concatenation by default):
  - direction (`forward`/`backward`) [Phase 1 only `forward`]
  - stride bucket / step info (keep interface now; useful once multi-stride data is added)
- masks:
  - valid-point mask (for padding/variable lengths)
  - value-mask (for masked patch objective)

Important constraint for masking:
- when masking a patch, mask `u` values (or a subset of `u` values)
- do not remove `x` (or `(t,x)`) coordinates
- keep role/type metadata visible

This preserves a well-posed prediction target for the masked objective.

## Backbone (Agreed Direction)

Backbone should be a transformer over typed observation patches/tokens, not an image-specific ViT patch embed.

Phase-1 guidance:
- transformer encoder over patch tokens
- outputs:
  - patch tokens
  - episode-level summary token / representation
- add DINO/iBOT-style heads on top (projection/prototype heads)

Reason:
- future compatibility with non-image modalities and variable-length contexts
- easier to preserve ICON semantics than forcing a fake image layout

### SSL Heads (Updated Implementation: DINO-style Projection Heads)

Current implementation now uses **DINO-style heads** for the three SSL objectives:
- `episode_head` (for `episode_dino_loss`)
- `operator_head` (for `operator_dino_loss`)
- `patch_head` (for `patch_ibot_loss`)

Each of these heads is:
- `n-layer MLP -> L2 norm -> linear(prototypes)`

This is closer to DINO/DINOv2 than the earlier Phase-1 implementation (which used a simpler `Linear -> GELU -> Linear` head).

Important separation:
- `quest_head` is **not** changed to the DINO-style projection head.
- `quest_head` remains a regression head used for PDE value prediction (`icon_sup_loss`), i.e. patch-level direct regression of `u`.

Default SSL-head config (current code defaults)
- `ssl_head_type = dino_mlp_l2_linear`
- `ssl_head_nlayers = 3`
- `ssl_head_hidden_dim = 384`
- `ssl_head_bottleneck_dim = 256`
- `ssl_head_l2_norm = true`
- `ssl_head_linear_bias = false`

Prototype output sizes (unchanged defaults)
- `episode_prototypes = 512`
- `operator_prototypes = 512`
- `patch_prototypes = 512`

Compatibility note (old checkpoints)
- A backward-compatible option is retained:
  - `ssl_head_type = legacy_mlp`
- Use this when loading checkpoints trained before the DINO-style SSL head change (otherwise head-shape mismatch is expected).

### Patch Content Embedding vs Positional Embedding (Phase-1 Implementation Note)

Current implementation does **not** use a single ViT-style image patch embed + sinusoidal PE.

Instead, each patch token is built in two steps:

1. `patch_proj` (content embedding; not positional embedding)
- For each patch, we collect per-point features and flatten them, then map to `D` with a linear layer.
- Per-point features are:
  - `x` coordinate
  - `u` value (may be masked/zero-filled)
  - `observed_mask` (whether `u` is truly visible)
  - `valid_mask` (whether the point is real vs patch padding)
- Why:
  - `observed_mask` avoids ambiguity between "true zero" and "hidden/masked then zero-filled"
  - `valid_mask` avoids padding leakage into content semantics
  - this is a simple but flexible patch-content encoder for non-image data

2. Additive metadata/position embeddings
- `role_emb`: token role (`demo_cond`, `demo_qoi`, `quest_cond`, `quest_qoi`)
- `slot_emb`: demo/quest slot index
- `x_patch_emb`: learned patch-position embedding along `x`
- `stride_mlp(stride)`: learned embedding of data time stride (broadcast to all tokens)

Data leakage note (important)
- `quest_qoi` values are not visible to the model input:
  - input `value_seq` is zero-filled
  - `observed=False` so `value_obs_mask=False`
  - ground-truth is stored separately as `target_values` for supervised loss only
- iBOT masking does **not** use `quest_qoi` as masked-token targets:
  - only `eligible_mask=True` patches are sampled
  - `eligible_mask=True` is assigned only to `observed=True` patches
  - therefore iBOT patch loss applies to visible patches (e.g., `demo_cond`, `demo_qoi`, `quest_cond`) and not `quest_qoi`

`stride_mlp` usefulness in current data
- In the current forward-only datasets used so far, `stride` is effectively constant (`200`)
- So `stride_mlp` carries little sample-specific information right now (it behaves like an almost constant bias)
- We keep it because it becomes useful immediately when mixing multiple strides (or future task variants)

## CLS Design (Hierarchical / Two-Level, Agreed Direction)

We agreed the hierarchical CLS idea is useful.

Two representation levels:

1. Episode-level CLS
- Represents one sampled episode/view
- Used for DINO-style cross-view alignment

2. Operator-level CLS (or operator-level projection/head)
- Used to encourage invariance across episodes sharing the same operator (`param` group)

Implementation note (partially decided):
- We will implement and keep both variants selectable by config:
  - two separate CLS tokens (`dual_tokens`)
  - one backbone CLS + two projection heads/objectives (`shared_token_dual_heads`)
- Phase-1 default variant: `shared_token_dual_heads`

### Hierarchical CLS Variants (Conceptual Difference + Tradeoffs)

#### Variant A: Two CLS tokens (`dual_tokens`)

Concept:
- The backbone carries two distinct summary tokens through attention:
  - one token is optimized to represent episode-level identity
  - one token is optimized to represent operator-level identity

What is fundamentally different:
- Representation separation happens inside the backbone itself.
- The model can allocate different subspaces/attention patterns to episode vs operator semantics during feature extraction.

Pros:
- Stronger inductive bias for disentangling two levels of identity
- Potentially cleaner representations for analysis/interpretability
- Can let episode/operator tokens attend differently to the same patch tokens

Cons:
- More moving parts and more optimization instability risk early on
- Harder to debug if the two tokens collapse or interfere
- Slightly more compute/memory and more implementation complexity

#### Variant B: One CLS token + two heads (`shared_token_dual_heads`)

Concept:
- The backbone produces one shared summary token.
- Two different heads/projectors map that same summary representation to:
  - episode-level objective
  - operator-level objective

What is fundamentally different:
- Representation sharing happens in the backbone; task separation is deferred to the heads.
- The backbone is encouraged to encode both semantics in one shared latent summary.

Pros:
- Simpler and usually more stable for a first implementation
- Easier to compare objectives because both use the same base summary
- Lower implementation complexity, easier integration with DINO-style heads

Cons:
- Episode/operator information may entangle more strongly
- The shared CLS may be dominated by whichever objective is easier/stronger
- Harder to get clean operator invariance if episode details leak into the shared representation

#### Practical recommendation for Phase 1 (discussion outcome)

- Implement both and switch via Hydra config
- Phase-1 default: start with `shared_token_dual_heads`
- Keep `dual_tokens` available as an ablation/upgrade path

## Training Objectives (Agreed)

Phase 1 uses three losses, with one optional switch:

1. `L_cls_dino` (DINO-like)
- Cross-view alignment on episode-level CLS using teacher-student distillation

2. `L_patch_ibot` (iBOT-like)
- Randomly mask patch values (`u`) on student side
- Match masked patch token distribution to teacher outputs

3. `L_icon_sup` (ICON supervised)
- Predict `quest_qoi_v` and compute supervised error
- This is ON by default (joint training)
- Must be configurable to turn OFF for ablations / SSL-only pretraining

Total loss (conceptual):

`L = λ_cls * L_cls_dino + λ_patch * L_patch_ibot + λ_sup * L_icon_sup`

Required interface decision (agreed):
- keep a config switch like `use_icon_supervised: true/false` (default `true`)

## View Design (Detailed, Agreed Direction)

This is the most important part of the DINO analogy.

### Principle

Different views should preserve the same underlying episode/operator semantics while changing observable subsets or local coverage.

Views must not change:
- operator identity (`param`)
- trajectory identity (same HDF5 record for episode-level DINO pairing)
- direction (`forward` in Phase 1)

### Global Views (two views, DINO-style)

Each episode produces two global views with high coverage.

Recommended global-view perturbations (combine a few, not all):
- demo subset perturbation:
  - sample overlapping but non-identical demo pairs
- x-resolution perturbation:
  - downsample or stride over x before patchization, then embed
- x-window coverage perturbation:
  - keep broad x coverage but with different window starts/strides
- mild value noise (small, optional):
  - small perturbation on observed `u` only
- demo order permutation (optional):
  - if model should be permutation-robust at demo level

Global views should still preserve enough information to identify the same episode.

### Local Views (included in Phase 1)

Local views are lower-coverage subviews analogous to DINO local crops.

Plain-language explanation:
- If a global view is a "mostly complete look" at one sampled episode,
- then a local view is a "partial look" at the same episode.
- In image DINO this is a small crop of the same image.
- In this PDE setting, it can be a smaller x-region and/or fewer demo/query observations from the same episode.

Recommended local-view forms:
- contiguous x-subdomain crop (small region)
- smaller number of demo pairs
- partial query coverage

Phase-1 decision:
- local views are included from the first implementation
- follow DINOv2 semantics:
  - teacher receives global views only
  - student receives both global and local views

Reason:
- this is a core part of the DINO/DINOv2 training signal, not just an optional augmentation detail

### Masking for `L_patch_ibot` (separate from view augmentation)

Masking is a separate transformation applied for the masked patch objective.

Masking policy (Phase 1):
- select a subset of patches from global views
- mask `u` values in selected patches
- keep coordinates and metadata visible
- teacher sees unmasked global views
- student sees masked version (for patch prediction/distillation)

This is conceptually closer to iBOT than to plain DINO.

### Batch Semantics (important clarification)

To match DINOv2-style training, the intended batch structure is:
- a batch contains multiple episode instances (multiple records/samplings)
- each instance contributes:
  - 2 global views
  - several local views (Phase 1: enabled)

This is different from "one whole batch = one record".

If we made an entire batch from a single record, then:
- gradient diversity would be much lower
- operator-level grouping across records would become impossible inside that batch
- the setup would deviate from the usual DINO/DINOv2 training regime

So the default plan is:
- DINO-style multi-instance batch
- view pairing is within each instance (same record/episode)

### Disallowed / risky view transforms (Phase 1)

Do not use these in the first implementation:
- mixing patches from different HDF5 records inside one positive pair
- changing `forward` to `backward`
- deleting coordinates (`x`) entirely when masking
- large noise that changes PDE trajectory semantics
- random x permutation inside a patch (breaks local structure)

## Metadata Notes: `eqn_id` and Grouping Keys

### What is `eqn_id`?

`eqn_id` is the equation index assigned during data generation in `icon_tutorial`:
- in datagen, each sampled coefficient tuple `(a,b,c)` gets an index `i`
- this index is stored in names such as:
  - HDF5 group name: `eid_<eqn_id>_sid_<seq_id>`
  - equation string: `..._eid<eqn_id>_sid<seq_id>_...`

For example:
- `eid_0_sid_0` means equation index 0, trajectory/sample index 0

### What is `sid` / `seq_id`?

- `sid` (or `seq_id` in code) identifies a trajectory / realization under the same equation/operator parameters
- same `eqn_id`, different `sid` => same operator, different trajectory/initial condition realization

### Caveat

- `eqn_id` is reliable inside one generated dataset family/run, but should not be assumed globally unique across independently generated datasets.
- For robust grouping, use both:
  - parsed `eqn_id` (helpful for debugging and names)
  - exact `param` tuple (main grouping metadata)

### Is operator grouping key important in Phase 1?

Short answer:
- less important than episode-level view construction for the first runnable version
- but important once we activate a true operator-level objective across different records

Practical Phase-1 stance:
- keep parsing/storing grouping metadata (`param`, parsed `eqn_id`, `sid`) in the data adapter
- do not over-engineer sampler grouping on day one
- start with DINO-style episode-level pairing
- add operator-group-aware sampling/loss after the base training loop is stable

## Forward-Only Phase-1 Policy (Agreed)

Phase 1 trains only on `forward` data.

Reason:
- reduces task ambiguity while validating the architecture
- simplifies view and supervision semantics

`backward` can be added later as:
- a separate task type with explicit direction embedding
- or a multi-task extension once forward-only training is stable

## Data Volume and Regeneration (Agreed)

Current data may be small for some hierarchical objectives or ablations.

If more data is needed:
- use `third_party/icon_tutorial` data generation code
- write output to `/scratch/...`
- keep the same HDF5 format and naming conventions as current data

This keeps the loader and spec stable.

## Phase-1 Suggested Implementation Order (No Code Yet)

1. Data adapter (forward-only)
- parse HDF5 records
- produce episode objects + metadata (`param`, direction, file/group ids)

2. Episode sampler and view generator
- episode-level views
- x-window patchization
- patch masking pipeline
- local views included (DINOv2-style teacher global / student global+local)

3. Backbone + heads
- typed-patch transformer backbone
- episode CLS / operator projection
- DINO/iBOT heads

4. Loss integration
- `L_cls_dino`
- `L_patch_ibot`
- `L_icon_sup` (default on, configurable off)

5. Ablation toggles
- no `L_icon_sup`
- no hierarchical operator objective
- no local views (for ablation only; default is enabled)
- CLS hierarchy mode switch (`dual_tokens` vs `shared_token_dual_heads`)

## Configuration Management (Hydra Requirement, Agreed)

Implementation should use Hydra-managed YAML configs.

Minimum configuration surfaces to expose:
- data:
  - forward-only file glob(s)
  - demo sampling settings
- patchization:
  - `window_size` (default `8`)
  - `window_stride`
  - padding / truncation strategy
- views:
  - global view settings
  - local view enable/disable and settings
- masking:
  - patch masking ratio / policy
- model:
  - backbone dimensions / layers
  - CLS hierarchy mode (`dual_tokens` | `shared_token_dual_heads`, default `shared_token_dual_heads`)
- losses:
  - weights `λ_cls`, `λ_patch`, `λ_sup`
  - `use_icon_supervised: true/false` (default `true`)
- train:
  - optimizer / schedule / precision / distributed runtime

## Open Questions (To Finalize Before Coding)

1. Phase-1 patch defaults (partially fixed)
- window size default fixed to `8`
- window stride default fixed to `8` (non-overlap)
- overlapping patch stride remains an ablation option

2. Phase-1 default CLS hierarchy mode
- default fixed to `shared_token_dual_heads`
- `dual_tokens` kept as configurable alternative/ablation

3. Local views in Phase 1 (fixed)
- included from day one
- DINOv2-style teacher global / student global+local

4. Operator grouping key
- grouping metadata should be parsed and preserved (`param`, `eqn_id`, `sid`)
- exact sampler/loss use of grouping metadata can be deferred until after base training is stable

5. Stride metadata handling
- current forward dataset uses one stride (`200`), so it is constant
- keep stride in metadata/interface now for future multi-stride training
- decide later whether stride is always embedded or only when multiple strides are present
