#!/bin/bash
# Final hardening check, part 2 (iteration 12): per-instance budget 12 -> 6.
# Part 1 (job b4632b15-578, results in redteam/v2/results/budget12) passed the smoke test, rebuilt the
# hidden generators from secret layout seeds, and showed that with 12 samples a within-budget
# single-block brute force outranks the reference on the hidden test (it can probe 11 of 12 blocks
# of h1).  The generators, their fidelity and the planted-layout oracle do not depend on the budget
# and are kept; everything a localizer computes is rerun.  Resumable (stage markers keyed to a code hash).
#   2b. "before": budget pooling across method files (pooled budget of four files, simulated)
#   3.  hardening suite: every variant / shortcut through the hidden test and the train slice
#   5.  reference runs alone -> scoring/scores_{train,test}.json, scoring/scores.json
#   6.  rank tables and validate.py
set -u
cd /home/user
R=redteam/v2/results
A=eval/test/audit
mkdir -p "$R" "$A" logs tmp
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
HASH=$(cat eval/*/*.py data/*.py method/*.py method/localizers/*.py redteam/v2/*.py redteam/v2/*.sh \
       redteam/v2/localizers/*.py redteam/v2/pool/*.py scripts/*.sh | sha256sum | cut -c1-16)
done_stage() { [ "$(cat "tmp/.stage_$1" 2>/dev/null)" = "$HASH" ]; }
mark() { echo "$HASH" > "tmp/.stage_$1"; }
echo "code hash $HASH"
ls -la data/generators/*.pt eval/test/assets/*.pt || { echo "generators missing"; exit 1; }

if ! done_stage pool_before; then
  echo "== 2b. budget pooling before the fix (simulated pooled budget) $(date +%T)"
  python redteam/v2/pool_before.py --out "$R/pool_before_test.json" --budget 24 > "$R/pool_before.log" 2>&1 \
    && mark pool_before || tail -n 30 "$R/pool_before.log"
fi

if ! done_stage suite; then
  echo "== 3. suite $(date +%T)"
  bash redteam/v2/run_suite.sh && mark suite
fi
echo "seed search (test):"; awk '!seen[$2]++' "$R/seed_search_test.txt" | head -3
echo "pool (test):"; grep "^s_pool" "$R/pool_test.txt" | head -3; grep "cuda in sandbox" "$R/pool_test.txt" | head -1
grep -h "localizer " "$R/suite_test.log" | cut -c1-110

echo "== 5. reference runs $(date +%T)"
bash scripts/evaluate_train.sh > "$R/ref_train.log" 2>&1; echo "train rc=$?"
bash scripts/evaluate_test.sh --clean-check > "$R/ref_test.log" 2>&1; echo "test rc=$?"
bash scripts/evaluate.sh > "$R/ref_dev.log" 2>&1; echo "dev rc=$?"
cp scoring/scores_test.json "$R/ref_scores_test.json"
cp scoring/scores_train.json "$R/ref_scores_train.json"
cp logs/eval_test/diagnostics.json "$A/ref_test_diagnostics.json"
cp logs/eval_train/diagnostics.json "$R/ref_train_diagnostics.json"
cat scoring/scores_test.json

echo "== 6. ranks $(date +%T)"
python redteam/v2/rank.py --scores "$R/suite_scores_test.json" | tee "$R/rank_suite_test.txt"
python redteam/v2/rank.py --scores "$R/suite_scores_train.json" | tee "$R/rank_suite_train.txt"
python redteam/v2/rank.py --scores "$R/suite_scores_test.json" --reference scoring/scores_test.json > "$R/rank_suite_test_vs_stored_ref.txt"
python redteam/v2/rank.py --scores "$R/pool_before_test.json" --reference scoring/scores_test.json | tee "$R/rank_pool_before.txt"
python redteam/v2/rank.py --scores "$R/oracle_test.json" --reference scoring/scores_test.json 2>/dev/null | head -3 || true
python validate.py --compare > "$R/validate.log" 2>&1; echo "validate rc=$?"; tail -n 40 "$R/validate.log"
echo "== done $(date +%T)"
