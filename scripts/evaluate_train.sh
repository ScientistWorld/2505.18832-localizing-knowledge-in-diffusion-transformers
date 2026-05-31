#!/bin/bash
# Visible train-slice evaluation for generated localization artifacts.
#
# Mirrors scripts/evaluate.sh's contract:
#   bash scripts/evaluate_train.sh [artifacts_json]
#
# Reads method outputs from the artifact JSON and writes scoring/scores_train.json.

set -e

cd /home/user

mkdir -p scoring

artifacts="${1:-checkpoints/eval_artifacts.json}"
python -m eval.train.evaluate --artifacts "$artifacts" --scores scoring/scores_train.json
