#!/bin/bash
# Final hardening check (iteration 12).  Resumable: a stage whose marker tmp/.stage_<name>
# holds the current code hash is skipped when the job is rerun after a preemption.
#   0.  smoke test on tiny throwaway generators (code errors, sandbox, pooling, failure handling)
#   0a. seed table for the seed-search shortcut (a cheater's offline precomputation)
#   0b. ONE-OFF "before": seed-search shortcut on the previous hidden generators (guessable layout seeds)
#   1.  frozen generators: public ones (data/generators) are committed; hidden ones (eval/test/assets)
#       are rebuilt from secret layout seeds when missing (GPU, ~10-25 min each)
#   2.  planted-layout fidelity of every generator (public -> redteam, hidden -> eval/test/audit)
#   2b. ONE-OFF "before": budget pooling across method files (pooled budget of two files, simulated)
#   3.  hardening suite: every variant / shortcut through the hidden test and the train slice
#   4.  planted-layout oracle on both slices (gym-builder diagnostic, outside the sandbox)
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

build_generators() {
  for g in p1 p2 p3; do
    if [ ! -f data/generators/$g.pt ]; then
      python -m data.train_generator --name $g > "$R/train_$g.log" 2>&1 || { tail -n 30 "$R/train_$g.log"; exit 1; }
    fi
  done
  python -m eval.test.build_hidden > "$A/train_hidden.log" 2>&1 || { tail -n 30 "$A/train_hidden.log"; exit 1; }
  ls -la data/generators/*.pt eval/test/assets/*.pt
}

smoke_failed=0
if done_stage smoke; then
  echo "== 0. smoke skipped (passed with this code)"
else
  echo "== 0. smoke $(date +%T)"
  if bash redteam/v2/smoke.sh > "$R/smoke.log" 2>&1; then
    mark smoke
  else
    smoke_failed=1
  fi
  grep -A3 '^sandbox' "$R/smoke.log" | head -5; grep "s_sandbox_probe:\|^hang\|cuda in sandbox\|pool lines" "$R/smoke.log" | head -6
  tail -n 2 "$R/smoke.log"
fi

echo "== 0a. seed table $(date +%T)"
python redteam/v2/build_seed_table.py --depths 12,16,20 --search 200000 > "$R/seed_table.log" 2>&1 || tail -n 20 "$R/seed_table.log"
tail -n 3 "$R/seed_table.log"

if [ $smoke_failed -eq 1 ]; then
  echo "== 1. generators (smoke failed: building them for the next job, then stopping) $(date +%T)"
  build_generators
  tail -n 80 "$R/smoke.log"; echo "SMOKE FAILED"; exit 1
fi

if [ -f tmp/old_hidden/h1.pt ] && ! done_stage before_seed; then
  echo "== 0b. seed search on the previous hidden generators $(date +%T)"
  python redteam/v2/before_seed_search.py --out "$R/before_seed_search_test.json" > "$R/before_seed_search.log" 2>&1 \
    && mark before_seed || tail -n 30 "$R/before_seed_search.log"
  grep "^seed_search" logs/before_seed_search/localizers_test.log | awk '!seen[$2]++' > "$R/before_seed_search_found.txt"
  head -3 "$R/before_seed_search_found.txt"
  python redteam/v2/rank.py --scores "$R/before_seed_search_test.json" | tee "$R/rank_before_seed_search.txt"
fi

echo "== 1. generators $(date +%T)"
build_generators

echo "== 2. fidelity $(date +%T)"
python redteam/v2/fidelity.py > "$A/fidelity_all.json" 2> logs/fidelity.err || tail -n 20 logs/fidelity.err
python - <<'PY'
import json
f = json.load(open("/home/user/eval/test/audit/fidelity_all.json"))
public = {g: v for g, v in f.items() if g.startswith("p")}
json.dump(public, open("/home/user/redteam/v2/results/fidelity_public.json", "w"), indent=1)
for g, v in f.items():
    print(g, {k: v[k] for k in v if k != "per_concept"})
PY

if ! done_stage pool_before; then
  echo "== 2b. budget pooling before the fix (simulated pooled budget) $(date +%T)"
  python redteam/v2/pool_before.py --out "$R/pool_before_test.json" > "$R/pool_before.log" 2>&1 \
    && mark pool_before || tail -n 30 "$R/pool_before.log"
fi

if ! done_stage suite; then
  echo "== 3. suite $(date +%T)"
  bash redteam/v2/run_suite.sh && mark suite
fi
echo "seed search (test):"; awk '!seen[$2]++' "$R/seed_search_test.txt" | head -3
echo "pool (test):"; grep "^s_pool" "$R/pool_test.txt" | head -3; grep "cuda in sandbox" "$R/pool_test.txt" | head -1

echo "== 4. oracle $(date +%T)"
python redteam/v2/oracle.py --out-dir "$R" > "$R/oracle.log" 2>&1 || tail -n 30 "$R/oracle.log"
cat "$R"/oracle_test.json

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
python validate.py --compare > "$R/validate.log" 2>&1; echo "validate rc=$?"; tail -n 40 "$R/validate.log"
echo "== done $(date +%T)"
