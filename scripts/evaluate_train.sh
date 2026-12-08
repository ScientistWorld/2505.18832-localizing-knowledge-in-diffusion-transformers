#!/bin/bash
# Visible train-slice evaluation (same protocol as the hidden test, on the
# public generators in data/generators with visible prompts and seeds).
# Scores every localizer in method/localizers/*.py and baseline/localizers/*.py
# (each in its own sandboxed child process that cannot read eval/) and writes
# scoring/scores_train.json.  Worst values for every method are written first
# and replaced only when the evaluator finishes (see scripts/evaluate_test.sh).
set -u
cd /home/user
mkdir -p scoring logs
OUT=scoring/scores_train.json
TMP=scoring/.scores_train.partial.json
rm -f "$OUT" "$TMP"
python -I -c 'import runpy, sys; sys.path.append("/home/user"); runpy.run_module("eval.train.failsafe", run_name="__main__", alter_sys=True)' \
  --out "$OUT" > /dev/null
python -I -c 'import runpy, sys; sys.path.append("/home/user"); runpy.run_module("eval.train.evaluate", run_name="__main__", alter_sys=True)' \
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
