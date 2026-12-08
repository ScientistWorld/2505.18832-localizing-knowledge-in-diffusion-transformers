#!/bin/bash
# Hidden test.  Runs with no arguments and scores every method on disk:
# every localizer in method/localizers/*.py and baseline/localizers/*.py is run
# on every concept of the hidden generators (eval/test/assets), each in its own
# sandboxed child process that cannot read eval/; the evaluator itself then
# generates the top-k interventions and scores them, and the result is written
# to scoring/scores_test.json.  Any stale scores_test.json is deleted first; if
# the evaluator fails, every method on disk is written with its worst values.
# Python runs isolated (-I) with the workspace last on its path, so files in the
# workspace cannot shadow the modules the evaluator imports.
set -u
cd /home/user
mkdir -p scoring logs
rm -f scoring/scores_test.json
python -I -c 'import runpy, sys; sys.path.append("/home/user"); runpy.run_module("eval.test.evaluate", run_name="__main__", alter_sys=True)' \
  --out scoring/scores_test.json "$@"
rc=$?
if [ $rc -ne 0 ] || [ ! -s scoring/scores_test.json ]; then
  echo "evaluator failed (rc=$rc); writing worst values" >&2
  python -I -c 'import runpy, sys; sys.path.append("/home/user"); runpy.run_module("eval.test.failsafe", run_name="__main__", alter_sys=True)' \
    --out scoring/scores_test.json
fi
exit $rc
