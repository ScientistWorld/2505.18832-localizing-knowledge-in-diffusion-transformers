#!/bin/bash
# Reproduce the reference end to end (no internet needed).
#   1. frozen generators: the public ones (data/generators) and the hidden ones (eval/test/assets)
#      are committed; they are only rebuilt from their fixed seeds when missing (GPU, ~10-25 min each)
#   2. score every localizer on disk (the reference method/localizers/attention_contribution.py and
#      the evaluator-owned controls) on the train slice and the hidden test
#      -> scoring/scores_train.json, scoring/scores_test.json, scoring/scores.json
# The hardening suite (variants and shortcuts through the hidden test) is redteam/v2/run_suite.sh;
# see HARDENING.md for its results.
set -u
cd /home/user
mkdir -p logs
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
for g in p1 p2 p3; do
  [ -f data/generators/$g.pt ] || python -m data.train_generator --name $g || exit 1
done
python -m eval.test.build_hidden || exit 1
bash scripts/evaluate_train.sh > logs/run_train.log 2>&1; echo "train rc=$?"
bash scripts/evaluate_test.sh > logs/run_test.log 2>&1; echo "test rc=$?"
bash scripts/evaluate.sh > logs/run_dev.log 2>&1; echo "dev rc=$?"
cat scoring/scores_test.json
python validate.py
