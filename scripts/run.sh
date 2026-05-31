#!/bin/bash
# CPU smoke test for the packaged core-claim artifacts.

set -e

cd /home/user

bash scripts/evaluate.sh checkpoints/eval_artifacts.json
bash scripts/evaluate_train.sh checkpoints/eval_artifacts.json
bash scripts/evaluate_test.sh checkpoints/eval_artifacts.json
python validate.py --compare
