#!/usr/bin/env bash
# Full pipeline: download data -> train both models -> evaluate -> analyse.
# Most of the time goes to the augmented training (audio is re-mixed every epoch)
# and the 72-condition noisy evaluation (102.6 min in the original notebook).
#
# Usage: bash scripts/run_all.sh
#   USE_SUBMITTED_CHECKPOINTS=1 bash scripts/run_all.sh   # skip training, evaluate checkpoints/
set -euo pipefail
cd "$(dirname "$0")/.."

python scripts/download_data.py

if [[ "${USE_SUBMITTED_CHECKPOINTS:-0}" == "1" ]]; then
  CKPT_DIR=checkpoints
else
  python scripts/train.py --experiment baseline
  python scripts/train.py --experiment augmented
  CKPT_DIR=outputs/checkpoints
fi

python scripts/evaluate.py --checkpoint-dir "$CKPT_DIR"
python scripts/analyze.py
python scripts/compute_checksums.py outputs --out outputs/SHA256SUMS.txt
echo "Done. Results in outputs/"
