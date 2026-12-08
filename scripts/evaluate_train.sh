#!/bin/bash
# Visible train-slice evaluation (same protocol as the hidden test, on the
# public generators in data/generators with visible prompts and seeds).
# Scores every localizer in method/localizers/*.py and baseline/localizers/*.py
# (each in its own sandboxed child process that cannot read eval/) and writes
# scoring/scores_train.json.
set -u
cd /home/user
mkdir -p scoring logs
rm -f scoring/scores_train.json
python -I -c 'import runpy, sys; sys.path.append("/home/user"); runpy.run_module("eval.train.evaluate", run_name="__main__", alter_sys=True)' \
  --out scoring/scores_train.json "$@"
rc=$?
if [ $rc -ne 0 ] || [ ! -s scoring/scores_train.json ]; then
  echo "evaluator failed (rc=$rc); writing worst values" >&2
  python -I -c 'import runpy, sys; sys.path.append("/home/user"); runpy.run_module("eval.train.failsafe", run_name="__main__", alter_sys=True)' \
    --out scoring/scores_train.json
fi
exit $rc
