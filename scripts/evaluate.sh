#!/bin/bash
# Development evaluation: the visible train-slice protocol (see
# scripts/evaluate_train.sh), written to scoring/scores.json.  Self-contained in
# eval/; never imports method/ (localizers are discovered on disk and run in
# child processes).
#
#   bash scripts/evaluate.sh
set -u
cd /home/user
mkdir -p scoring logs
python -m eval.train.evaluate --out scoring/scores.json --diagnostics logs/eval_train/diagnostics_dev.json "$@"
