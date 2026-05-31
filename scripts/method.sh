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
LOCALIZATION_DEPTH="${LOCALIZATION_DEPTH:-8}"
LOCALIZATION_K="${LOCALIZATION_K:-5}"
LOCALIZATION_SWEEP_K="${LOCALIZATION_SWEEP_K:-3,5,6}"
MAX_EVAL_EXAMPLES="${MAX_EVAL_EXAMPLES:-72}"

python -m method.train --output checkpoints/tiny_dit.pt "$@"
python -m method.localize --checkpoint checkpoints/tiny_dit.pt --output checkpoints/localization.json --k "$LOCALIZATION_K"
bash scripts/baseline.sh random_blocks
bash scripts/baseline.sh least_blocks
artifact_args=(
  --checkpoint checkpoints/tiny_dit.pt
  --localized-blocks checkpoints/localization.json
  --random-blocks checkpoints/random_blocks.json
  --least-blocks checkpoints/least_blocks.json
  --output checkpoints/eval_artifacts.json
  --max-examples "$MAX_EVAL_EXAMPLES"
)
if [ -n "$LOCALIZATION_SWEEP_K" ]; then
  artifact_args+=(--sweep-k "$LOCALIZATION_SWEEP_K")
fi
python -m method.generate_artifacts "${artifact_args[@]}"
bash scripts/evaluate.sh checkpoints/eval_artifacts.json
