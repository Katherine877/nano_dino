# PBS Job Submission (GPU Cluster)

This guide is for submitting `.pbs` jobs on the GPU cluster for this repo.
It covers the shortest path for training/evaluation and the common commands a new teammate needs.

## Prerequisites

Run these once after cloning:

```bash
bash scripts/setup/init_submodules.sh
bash scripts/setup/link_runtime_to_scratch.sh
bash scripts/setup/install_uv_env.sh
```

Make sure the repo has a working `.venv` and the runtime directories are linked to `/scratch`.

## PBS Scripts in This Repo

- `scripts/pbs/train.pbs`: train only
- `scripts/pbs/eval.pbs`: eval only
- `scripts/pbs/train_eval.pbs`: train then eval
- `scripts/pbs/env.pbs.sh`: cluster runtime env (`ICON_DATA_ROOT`, `ICON_OUTPUT_ROOT`, `ICON_CKPT_ROOT`)


## 1. Submit a Training Job

From repo root:

```bash
export WANDB_API_KEY=...
qsub scripts/pbs/train.pbs
```

Check job status:

```bash
qstat
qstat <JOB_ID>
```

Expected behavior:
- Job starts on a GPU node.
- `qstat` shows `Queue` as `small` for the default 1-GPU train script.

## 2. Submit an Evaluation Job

```bash
export WANDB_API_KEY=...
qsub scripts/pbs/eval.pbs
```

This uses the eval entrypoint in `src/icondino/eval/run_eval.py`.

## 3. Submit a Train+Eval Job

```bash
export WANDB_API_KEY=...
qsub scripts/pbs/train_eval.pbs
```

This runs training first, then runs eval using the latest checkpoint under:

```text
${ICON_CKPT_ROOT}/icondino/latest.pt
```

## 4. Adjust Resources (GPU / CPU / Memory / Walltime)

Edit the header in the corresponding `.pbs` file before submission:

```bash
#PBS -l walltime=24:00:00
#PBS -l select=1:ngpus=1:ncpus=8:mem=64gb
```

Common changes:
- Increase `walltime` for longer runs
- Increase `ncpus` if using more dataloader workers
- Increase `mem` if batch size or workers are larger

## 5. Logs and Outputs

PBS stdout/stderr are written to the repo root with names like:

```text
icondino-train.o<JOB_ID>
icondino-eval.o<JOB_ID>
```

Useful commands:

```bash
ls -1 *.o*
tail -n 200 icondino-train.o<JOB_ID>
```

Checkpoints and runtime outputs are stored via the repo symlinks (under `/scratch/...`).

## 6. Stop a Job

```bash
qdel <JOB_ID>
```

## 7. Minimal Working Flow (Recommended)

```bash
qsub scripts/pbs/train.pbs
qstat
tail -n 200 icondino-train.o<JOB_ID>
```

After training finishes:

```bash
qsub scripts/pbs/eval.pbs
```

## Notes for This Repo

- Default training/eval commands are Hydra-based (`icondino.train.train`, `icondino.eval.run_eval`).
- Runtime directories (`data`, `checkpoints`, `outputs`) are symlinked to `/scratch` by `scripts/setup/link_runtime_to_scratch.sh`.
- The current Phase-1 setup uses forward WENO linear data by default.
