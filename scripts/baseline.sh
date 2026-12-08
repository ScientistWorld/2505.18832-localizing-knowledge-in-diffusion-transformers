#!/bin/bash
# The controls are owned by the evaluator and scored with every method:
#   random_ranking      - random block order per concept (3 fixed draws, averaged)
#   least_contribution  - blocks ordered from the lowest concept-token attention
#                         contribution (computed by the evaluator, same budget)
# Both appear in scoring/scores_{train,test}.json after:
set -e
cd /home/user
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
