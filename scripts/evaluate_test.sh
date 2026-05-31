#!/bin/bash
# Held-out test-slice evaluation for generated localization artifacts.
#
# Mirrors scripts/evaluate.sh's contract:
#   bash scripts/evaluate_test.sh [artifacts_json]
#
# Reads method outputs from the artifact JSON and writes scoring/scores_test.json.
# If scoring/scores_train.json exists, the same experiment/method entries are
# evaluated on the held-out slice for a direct train/test comparison.

set -e

cd /home/user

mkdir -p scoring

artifacts="${1:-checkpoints/eval_artifacts.json}"
python -m eval.test.evaluate \
  --artifacts "$artifacts" \
  --scores scoring/scores_test.json \
  --train-scores scoring/scores_train.json
