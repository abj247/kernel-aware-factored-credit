#!/bin/bash
# Benchmarks for the training runs of 3_train.sh. Same groups; main also scores the untrained editor.
#   bash experiments/4_evaluate.sh main
set -euo pipefail
source experiments/common.sh
mb()  { run eval_mb  scripts/eval/magicbrush.py "$@"; }
pie() { run eval_pie scripts/eval/piebench.py "$@"; }
for group in "${@:-main}"; do
  case $group in
    main)      mb base {kafe,control,dec_3x3}_s{1,2,6}_u280; pie base {kafe,control,dec_3x3}_s1_u280 ;;
    baselines) for f in mb pie; do $f flow_grpo_s1_u40 box_all_s1_u40 box_dec_s1_u280 wrong_kernel_s1_u280; done ;;
    ablations) mb {kernel50,own_cell,kafe_all_steps,kafe_w1}_s1_u280 ;;
    size)      mb {control_rescaled,control_lowweight}_s1_u280 ;;
    *) echo "unknown group: $group (main, baselines, ablations, size)"; exit 1 ;;
  esac
done
