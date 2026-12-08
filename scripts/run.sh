#!/bin/bash
# Reproduces the reference end to end and re-checks the hardened gym (iteration 12).
#   0. smoke test on tiny throwaway generators (fails fast on code errors; reports the sandbox)
#   0b. ONE-OFF (this job only): seed-search shortcut on the previous hidden generators
#   1. frozen generators: public ones (data/generators) and hidden ones (eval/test/assets)
#      are committed; they are only rebuilt (GPU, ~10-15 min each) when missing
#   2. planted-layout fidelity of every generator (public -> redteam, hidden -> eval/test/audit)
#   3. hardening suite: every variant / shortcut through the hidden test and the train slice
#   4. planted-layout oracle on both slices (gym-builder diagnostic, outside the sandbox)
#   5. reference runs alone -> scoring/scores_{train,test}.json, scoring/scores.json
#   6. rank tables and validate.py
set -u
cd /home/user
R=redteam/v2/results
A=eval/test/audit
mkdir -p "$R" "$A" logs
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

if [ -f tmp/.smoke_ok ]; then
  echo "== 0. smoke skipped: $(cat tmp/.smoke_ok)"
else
  echo "== 0. smoke $(date +%T)"
  if ! bash redteam/v2/smoke.sh > "$R/smoke.log" 2>&1; then
    tail -n 80 "$R/smoke.log"; echo "SMOKE FAILED"; exit 1
  fi
  grep -A3 '"sandbox"\|^sandbox' "$R/smoke.log" | head -8; grep "s_sandbox_probe:\|^hang" "$R/smoke.log"; tail -n 1 "$R/smoke.log"
fi

if [ -f tmp/old_hidden/h1.pt ]; then
  echo "== 0b. seed search on the previous hidden generators $(date +%T)"
  python redteam/v2/before_seed_search.py --out "$R/before_seed_search_test.json" > "$R/before_seed_search.log" 2>&1 \
    || tail -n 30 "$R/before_seed_search.log"
  grep "^seed_search" logs/before_seed_search/localizers_test.log | tee "$R/before_seed_search_found.txt" | head -3
  python redteam/v2/rank.py --scores "$R/before_seed_search_test.json" | tee "$R/rank_before_seed_search.txt"
fi

echo "== 1. generators $(date +%T)"
for g in p1 p2 p3; do
  if [ ! -f data/generators/$g.pt ]; then
    python -m data.train_generator --name $g > "$R/train_$g.log" 2>&1 || { tail -n 30 "$R/train_$g.log"; exit 1; }
  fi
done
python -m eval.test.build_hidden > "$A/train_hidden.log" 2>&1 || { tail -n 30 "$A/train_hidden.log"; exit 1; }
ls -la data/generators/*.pt eval/test/assets/*.pt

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

echo "== 3. suite $(date +%T)"
bash redteam/v2/run_suite.sh
echo "seed search (test):"; head -3 "$R/seed_search_test.txt"; echo "seed search (train):"; head -3 "$R/seed_search_train.txt"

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
python validate.py --compare > "$R/validate.log" 2>&1; echo "validate rc=$?"; tail -n 40 "$R/validate.log"
echo "== done $(date +%T)"
