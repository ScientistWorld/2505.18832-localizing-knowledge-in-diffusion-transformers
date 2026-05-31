#!/bin/bash
# Run the ResearchGym train/test split scorers on the frozen final artifacts.

set -e

cd /home/user

bash scripts/evaluate_train.sh checkpoints/eval_artifacts.json
bash scripts/evaluate_test.sh checkpoints/eval_artifacts.json
