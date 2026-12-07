#!/bin/bash
# The paper's method is the localizer method/localizers/attention_contribution.py
# (per-concept attention-contribution ranking).  It needs no training: the
# evaluators run it on each generator through the budgeted handle.  This script
# scores it (with every other localizer on disk) on the train and test slices.
set -e
cd /home/user
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
