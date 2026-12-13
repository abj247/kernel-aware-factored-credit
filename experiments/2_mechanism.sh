#!/bin/bash
# Where tokens act and whether kernel credit finds it: Fig. 2, Sec. 5.2 and 5.3, Tables S1 and S2, Fig. S1.
set -euo pipefail
source experiments/common.sh
run loc_klein      scripts/probes/locality.py --editor klein --n 8
run loc_klein_base scripts/probes/locality.py --editor klein_base --n 6 --states 1 10 16 18 19 20
run loc_kontext    scripts/probes/locality.py --editor kontext --n 32
run loc_qwen       scripts/probes/locality.py --editor qwen --n 32
run kernel_klein      scripts/probes/kernel.py --editor klein
run kernel_klein_bf16 scripts/probes/kernel.py --editor klein --decoder bf16
run kernel_kontext    scripts/probes/kernel.py --editor kontext
run grad_klein   scripts/probes/gradient.py --editor klein --bf16_rewards
run grad_kontext scripts/probes/gradient.py --editor kontext
