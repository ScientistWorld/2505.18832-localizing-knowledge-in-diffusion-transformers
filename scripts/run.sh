#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user
export LOCALIZATION_DEPTH="${LOCALIZATION_DEPTH:-8}"
export LOCALIZATION_K="${LOCALIZATION_K:-5}"
export MAX_EVAL_EXAMPLES="${MAX_EVAL_EXAMPLES:-72}"

if [ -f checkpoints/tiny_dit.pt ]; then
  echo "Reusing existing checkpoint checkpoints/tiny_dit.pt"
  python -m method.localize --checkpoint checkpoints/tiny_dit.pt --output checkpoints/localization.json --k "$LOCALIZATION_K"
  bash scripts/baseline.sh random_blocks
  bash scripts/baseline.sh least_blocks
  artifact_args=(
    --checkpoint checkpoints/tiny_dit.pt \
    --localized-blocks checkpoints/localization.json \
    --random-blocks checkpoints/random_blocks.json \
    --least-blocks checkpoints/least_blocks.json \
    --output checkpoints/eval_artifacts.json \
    --max-examples "$MAX_EVAL_EXAMPLES"
  )
  if [ -n "${LOCALIZATION_SWEEP_K:-}" ]; then
    artifact_args+=(--sweep-k "$LOCALIZATION_SWEEP_K")
  fi
  python -m method.generate_artifacts "${artifact_args[@]}"
  bash scripts/evaluate.sh checkpoints/eval_artifacts.json
else
  bash scripts/method.sh --epochs 160 --batch-size 64 --depth 8 --dim 96 --heads 4
fi
python validate.py --compare
