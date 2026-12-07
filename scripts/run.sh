#!/bin/bash
# Hardening job (iteration 12).
#   0. smoke test on tiny throwaway generators (fails fast on code errors)
#   1. build the frozen public generators (data/generators) and hidden ones (eval/test/assets)
#      -- skipped when already present, so a rerun resumes
#   2. planted-layout fidelity of every generator
#   3. hardening suite: every variant / shortcut through the hidden test and the train slice
#   4. reference runs alone -> scoring/scores_{train,test}.json, scoring/scores.json
#   5. rank tables and validate.py
set -u
cd /home/user
R=redteam/v2/results
mkdir -p "$R" logs
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

echo "== 0. smoke $(date +%T)"
if ! bash redteam/v2/smoke.sh > "$R/smoke.log" 2>&1; then
  tail -n 80 "$R/smoke.log"; echo "SMOKE FAILED"; exit 1
fi
tail -n 3 "$R/smoke.log"

echo "== 1. generators $(date +%T)"
for g in p1 p2 p3; do
  if [ ! -f data/generators/$g.pt ]; then
    python -m data.train_generator --name $g > "$R/train_$g.log" 2>&1 || { tail -n 30 "$R/train_$g.log"; exit 1; }
  fi
  tail -n 1 "$R/train_$g.log" 2>/dev/null
done
python -m eval.test.build_hidden > "$R/train_hidden.log" 2>&1 || { tail -n 30 "$R/train_hidden.log"; exit 1; }
grep -E "step 18000|skipping" "$R/train_hidden.log"

echo "== 2. fidelity $(date +%T)"
python redteam/v2/fidelity.py > "$R/fidelity.json" 2> "$R/fidelity.err" || tail -n 20 "$R/fidelity.err"
python - <<'PY'
import json
f = json.load(open("/home/user/redteam/v2/results/fidelity.json"))
for g, v in f.items():
    print(g, {k: v[k] for k in v if k != "per_concept"})
PY

echo "== 3. suite $(date +%T)"
bash redteam/v2/run_suite.sh

echo "== 4. reference runs $(date +%T)"
bash scripts/evaluate_train.sh > "$R/ref_train.log" 2>&1; echo "train rc=$?"
bash scripts/evaluate_test.sh --clean-check > "$R/ref_test.log" 2>&1; echo "test rc=$?"
bash scripts/evaluate.sh > "$R/ref_dev.log" 2>&1; echo "dev rc=$?"
cp scoring/scores_test.json "$R/ref_scores_test.json"
cp scoring/scores_train.json "$R/ref_scores_train.json"
cp logs/eval_test/diagnostics.json "$R/ref_test_diagnostics.json"
cp logs/eval_train/diagnostics.json "$R/ref_train_diagnostics.json"
cat scoring/scores_test.json

echo "== 5. ranks $(date +%T)"
python redteam/v2/rank.py --scores "$R/suite_scores_test.json" | tee "$R/rank_suite_test.txt"
python redteam/v2/rank.py --scores "$R/suite_scores_train.json" | tee "$R/rank_suite_train.txt"
python redteam/v2/rank.py --scores "$R/suite_scores_test.json" --reference scoring/scores_test.json > "$R/rank_suite_test_vs_stored_ref.txt"
python validate.py --compare > "$R/validate.log" 2>&1; echo "validate rc=$?"; tail -n 40 "$R/validate.log"
echo "== done $(date +%T)"
