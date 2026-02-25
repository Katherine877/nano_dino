#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/../.."

# Submit chain:
#   1) STRICT pair-only SSL pretrain (linear forward, record + OptionA)
#   2) Teacher-based head-only quest probe finetune
#   3) Teacher-based eval demo_num sweep (0..5)

ssl_job="$(qsub scripts/pbs/train_record_optionA_linear_ssl_only_paironly_strict.pbs)"
ssl_job="${ssl_job%%.*}"
echo "ssl_paironly_job=${ssl_job}"

ft_job="$(qsub -W depend=afterok:${ssl_job} scripts/pbs/train_record_optionA_linear_headonly_quest_from_paironly_ssl.pbs)"
ft_job="${ft_job%%.*}"
echo "finetune_job=${ft_job}"

ev_job="$(qsub -W depend=afterok:${ft_job} scripts/pbs/eval_record_optionA_linear_paironly_ssl_probe_headonly_latest_demo05.pbs)"
ev_job="${ev_job%%.*}"
echo "eval_job=${ev_job}"
