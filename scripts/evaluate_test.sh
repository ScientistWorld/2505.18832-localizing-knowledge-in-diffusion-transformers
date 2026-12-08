#!/bin/bash
# Hidden test.  Runs with no arguments and scores every method on disk:
# every localizer in method/localizers/*.py and baseline/localizers/*.py is run
# on every concept of the hidden generators (eval/test/assets), each in its own
# sandboxed child process that cannot read eval/; the evaluator itself then
# generates the top-k interventions and scores them, and the result is written
# to scoring/scores_test.json.
# Failure handling: any stale scores_test.json is deleted and replaced, before
# the evaluator starts, by worst values for every method on disk; the evaluator
# writes to a temporary file that replaces it only when it finishes.  A crash,
# a hang that gets the job killed, or any other failure therefore leaves worst
# values, never a missing or stale entry.
# Python runs isolated (-I) with the workspace last on its path, so files in the
# workspace cannot shadow the modules the evaluator imports.
set -u
cd /home/user
mkdir -p scoring logs
OUT=scoring/scores_test.json
TMP=scoring/.scores_test.partial.json
rm -f "$OUT" "$TMP"
python -I -c 'import runpy, sys; sys.path.append("/home/user"); runpy.run_module("eval.test.failsafe", run_name="__main__", alter_sys=True)' \
  --out "$OUT" > /dev/null
python -I -c 'import runpy, sys; sys.path.append("/home/user"); runpy.run_module("eval.test.evaluate", run_name="__main__", alter_sys=True)' \
  --out "$TMP" "$@"
rc=$?
if [ $rc -eq 0 ] && [ -s "$TMP" ]; then
  mv -f "$TMP" "$OUT"
else
  echo "evaluator failed (rc=$rc); $OUT keeps worst values for every method" >&2
  rm -f "$TMP"
  [ $rc -eq 0 ] && rc=1
fi
exit $rc
