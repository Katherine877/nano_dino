# PBS Quickstart

- Submit: `qsub scripts/pbs/train.pbs`
- Train + eval: `qsub scripts/pbs/train_eval.pbs`
- Check: `qstat -u $USER`
- Logs: inspect `.o*`/`.e*` files in submit directory
- Interactive GPU shell (PBS Pro): `qsub -I -q gpu -l select=1:ncpus=8:ngpus=1:mem=64gb -l walltime=02:00:00`
