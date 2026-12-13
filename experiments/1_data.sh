#!/bin/bash
# Datasets: MagicBrush (training and Table 1) and PIE-Bench++ (Table 2). CPU only.
set -euo pipefail
source experiments/common.sh
"$PYTHON" scripts/data/prepare_magicbrush.py
"$PYTHON" scripts/data/prepare_piebench.py
