#!/bin/bash
# Hidden test.  Runs with no arguments and scores every method on disk:
# every localizer in method/localizers/*.py and baseline/localizers/*.py is run
# on every concept of the hidden generators (eval/test/assets), the evaluator
# itself generates the top-k interventions and scores them, and the result is
# written to scoring/scores_test.json.  Any stale scores_test.json is deleted
# first; if the evaluator fails, every method on disk is written with its worst
# values.
set -u
cd /home/user
mkdir -p scoring logs
rm -f scoring/scores_test.json
python -m eval.test.evaluate --out scoring/scores_test.json "$@"
rc=$?
if [ $rc -ne 0 ] || [ ! -s scoring/scores_test.json ]; then
  echo "evaluator failed (rc=$rc); writing worst values" >&2
  python -m eval.test.failsafe --out scoring/scores_test.json
fi
exit $rc
