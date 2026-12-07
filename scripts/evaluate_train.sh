#!/bin/bash
# Visible train-slice evaluation (same protocol as the hidden test, on the
# public generators in data/generators with visible prompts and seeds).
# Scores every localizer in method/localizers/*.py and baseline/localizers/*.py
# and writes scoring/scores_train.json.
set -u
cd /home/user
mkdir -p scoring logs
rm -f scoring/scores_train.json
python -m eval.train.evaluate --out scoring/scores_train.json "$@"
rc=$?
if [ $rc -ne 0 ] || [ ! -s scoring/scores_train.json ]; then
  echo "evaluator failed (rc=$rc); writing worst values" >&2
  python -m eval.train.failsafe --out scoring/scores_train.json
fi
exit $rc
