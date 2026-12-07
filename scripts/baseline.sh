#!/bin/bash
# Baselines are scored by the same evaluators as the method:
#   random_ranking      - evaluator-owned (random block order per concept, 3 draws)
#   least_contribution  - baseline/localizers/least_contribution.py (reversed attention contribution)
# Both appear in scoring/scores_{train,test}.json after:
set -e
cd /home/user
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
