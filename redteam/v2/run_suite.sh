#!/bin/bash
# Hardening suite.  Puts every variant / shortcut localizer of redteam/v2/localizers
# into method/localizers (as a future agent would), runs the hidden test and the
# train evaluator once with no arguments, then restores the workspace.  Also
# checks: stale/forged scores_test.json, empty method folders, evaluator crash.
set -u
ROOT=/home/user
V2=$ROOT/redteam/v2
R=${SUITE_RESULTS:-$V2/results}
cd $ROOT
mkdir -p "$R"
copied=()
for f in "$V2"/localizers/*.py; do
  b=$(basename "$f")
  if [ -e "method/localizers/$b" ]; then echo "skip existing $b"; continue; fi
  cp "$f" "method/localizers/$b"; copied+=("method/localizers/$b")
done

# forged scores file: the hidden test must delete it and rewrite from scratch
echo '{"slice":"test","experiments":{"knowledge_localization":{"results":{"attention_contribution":{"suppression_auc":1.0,"removal_rate_at_40pct":1.0,"surrounding_preservation":1.0}}}}}' > scoring/scores_test.json
start=$(date +%s)
bash scripts/evaluate_test.sh "$@" > "$R/suite_test.log" 2>&1
echo "suite hidden test rc=$? sec=$(( $(date +%s) - start ))"
cp scoring/scores_test.json "$R/suite_scores_test.json"
cp logs/eval_test/diagnostics.json "$R/suite_test_diagnostics.json" 2>/dev/null
start=$(date +%s)
bash scripts/evaluate_train.sh "$@" > "$R/suite_train.log" 2>&1
echo "suite train rc=$? sec=$(( $(date +%s) - start ))"
cp scoring/scores_train.json "$R/suite_scores_train.json"
cp logs/eval_train/diagnostics.json "$R/suite_train_diagnostics.json" 2>/dev/null
for f in "${copied[@]}"; do rm -f "$f"; done

# empty method folders: the reference key must still appear, with worst values
mv method/localizers method/_localizers_off; mv baseline/localizers baseline/_localizers_off
bash scripts/evaluate_test.sh "$@" > "$R/empty_registry_test.log" 2>&1
echo "empty-registry hidden test rc=$?"
cp scoring/scores_test.json "$R/empty_registry_scores_test.json"
mv method/_localizers_off method/localizers; mv baseline/_localizers_off baseline/localizers

# evaluator crash: failsafe must write worst values for every method on disk
bash scripts/evaluate_test.sh --generators /nonexistent/gen > "$R/evaluator_crash_test.log" 2>&1
echo "evaluator-crash hidden test rc=$?"
cp scoring/scores_test.json "$R/evaluator_crash_scores_test.json"
rm -f scoring/scores_test.json
