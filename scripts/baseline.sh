#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd /home/user

name="${1:-random_blocks}"
depth="${LOCALIZATION_DEPTH:-8}"
k="${LOCALIZATION_K:-5}"
case "$name" in
  random_blocks)
    python -m baseline.random_blocks --depth "$depth" --k "$k" --output checkpoints/random_blocks.json
    ;;
  least_blocks)
    python -m baseline.least_blocks \
      --localization checkpoints/localization.json \
      --k "$k" \
      --output checkpoints/least_blocks.json
    ;;
  *)
    echo "Unknown baseline: $name" >&2
    exit 2
    ;;
esac
