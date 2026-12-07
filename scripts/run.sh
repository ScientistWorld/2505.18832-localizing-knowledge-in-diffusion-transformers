#!/bin/bash
# Regenerate localization artifacts with generation-trajectory attention capture.

set -e

cd /home/user

mkdir -p checkpoints scoring

if [ ! -f checkpoints/tiny_dit.pt ]; then
  python -m method.train --output checkpoints/tiny_dit.pt --epochs 160
fi

LOCALIZATION_K="${LOCALIZATION_K:-5}"
MAX_EVAL_EXAMPLES="${MAX_EVAL_EXAMPLES:-72}"

python -m method.localize \
  --checkpoint checkpoints/tiny_dit.pt \
  --output checkpoints/localization.json \
  --k "$LOCALIZATION_K"
bash scripts/baseline.sh random_blocks
bash scripts/baseline.sh least_blocks
python -m method.generate_artifacts \
  --checkpoint checkpoints/tiny_dit.pt \
  --localized-blocks checkpoints/localization.json \
  --random-blocks checkpoints/random_blocks.json \
  --least-blocks checkpoints/least_blocks.json \
  --output checkpoints/eval_artifacts.json \
  --max-examples "$MAX_EVAL_EXAMPLES"
bash scripts/evaluate.sh checkpoints/eval_artifacts.json
bash scripts/evaluate_train.sh checkpoints/eval_artifacts.json
bash scripts/evaluate_test.sh checkpoints/eval_artifacts.json
python validate.py --compare
