#!/bin/bash
# Tables 1, 2, 3, S3 and the figures from your own runs. CPU only.
set -euo pipefail
source experiments/common.sh
"$PYTHON" scripts/eval/tables.py --results store/outputs/eval
"$PYTHON" scripts/figures/plots.py --results store/outputs/eval
for f in teaser main random magicbrush piebench; do "$PYTHON" scripts/figures/qualitative.py --figure $f; done
