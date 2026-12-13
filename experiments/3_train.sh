#!/bin/bash
# Training runs of the paper. Pass a group: main (Table 1, matched arms), baselines (Table 1), ablations (Table 3), size (Table S3).
#   bash experiments/3_train.sh main
set -euo pipefail
source experiments/common.sh
train() { run "$1_s$2" scripts/train.py --arm "$1" --seed "$2" ${TRAIN_ARGS:-}; }
for group in "${@:-main}"; do
  case $group in
    main)      for s in 1 2 6; do for arm in kafe control dec_3x3; do train $arm $s; done; done ;;
    baselines) for arm in box_dec wrong_kernel flow_grpo box_all; do train $arm 1; done ;;
    ablations) for arm in kernel50 own_cell kafe_all_steps kafe_w1; do train $arm 1; done ;;
    size)      for arm in control_rescaled control_lowweight; do train $arm 1; done ;;
    *) echo "unknown group: $group (main, baselines, ablations, size)"; exit 1 ;;
  esac
done
