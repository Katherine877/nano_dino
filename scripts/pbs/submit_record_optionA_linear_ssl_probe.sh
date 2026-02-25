#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/../.."

# Submit chain:
#   1) SSL-only pretrain on linear forward (record + OptionA)
#   2) Freeze backbone, train quest_head only
#   3) Eval demo_num sweep (0..5)

ssl_job="$(qsub scripts/pbs/train_record_optionA_linear_ssl_only.pbs)"
ssl_job="${ssl_job%%.*}"
echo "ssl_job=${ssl_job}"

ft_job="$(qsub -W depend=afterok:${ssl_job} scripts/pbs/train_record_optionA_linear_headonly_quest_from_ssl.pbs)"
ft_job="${ft_job%%.*}"
echo "finetune_job=${ft_job}"

ev_job="$(qsub -W depend=afterok:${ft_job} scripts/pbs/eval_record_optionA_linear_ssl_probe_headonly_latest_demo05.pbs)"
ev_job="${ev_job%%.*}"
echo "eval_job=${ev_job}"
