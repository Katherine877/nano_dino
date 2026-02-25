#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/../.."

# Submit chain:
#   1) Train global MLP probe on strict pair-only SSL checkpoint (teacher backbone frozen)
#   2) Eval best MLP probe with demo_num sweep 0..5

tr_job="$(qsub scripts/pbs/train_record_optionA_linear_paironly_ssl_global_mlp_probe.pbs)"
tr_job="${tr_job%%.*}"
echo "global_mlp_probe_train_job=${tr_job}"

ev_job="$(qsub -W depend=afterok:${tr_job} scripts/pbs/eval_record_optionA_linear_paironly_ssl_global_mlp_probe_latest_demo05.pbs)"
ev_job="${ev_job%%.*}"
echo "global_mlp_probe_eval_job=${ev_job}"
