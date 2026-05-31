#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

mkdir -p checkpoints scoring

python -m method.train --output checkpoints/tiny_dit.pt "$@"
python -m method.localize --checkpoint checkpoints/tiny_dit.pt --output checkpoints/localization.json --k 3
bash scripts/baseline.sh random_blocks
python -m method.generate_artifacts \
  --checkpoint checkpoints/tiny_dit.pt \
  --localized-blocks checkpoints/localization.json \
  --random-blocks checkpoints/random_blocks.json \
  --output checkpoints/eval_artifacts.json
bash scripts/evaluate.sh checkpoints/eval_artifacts.json
