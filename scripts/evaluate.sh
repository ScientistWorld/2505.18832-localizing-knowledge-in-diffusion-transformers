#!/bin/bash
# Development evaluation: the visible train-slice protocol (see
# scripts/evaluate_train.sh), written to scoring/scores.json.  Self-contained in
# eval/; never imports method/ (localizers are discovered on disk and run in
# sandboxed child processes).
#
#   bash scripts/evaluate.sh
set -u
cd /home/user
mkdir -p scoring logs
python -I -c 'import runpy, sys; sys.path.append("/home/user"); runpy.run_module("eval.train.evaluate", run_name="__main__", alter_sys=True)' \
  --out scoring/scores.json --diagnostics logs/eval_train/diagnostics_dev.json "$@"
