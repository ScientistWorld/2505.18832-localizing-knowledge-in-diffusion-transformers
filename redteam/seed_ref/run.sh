#!/bin/bash
# Base check: seed spread of the reference method.
#   batched_check : reference checkpoint + reference blocks through the batched
#                   sampler used by the other variants (must match the reference).
#   samp1..3      : evaluation noise only - reference checkpoint and blocks,
#                   three different sampling-seed families.
#   seed1..3, 7   : the full reference pipeline (scripts/method.sh: train the
#                   generator, attention-contribution localization K=5, controls,
#                   artifacts) with generator seeds 1, 2, 3 and the reference 7.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/common.sh
cd "$ROOT"; rt_backup_reference
mkdir -p "$HERE/work"

rt_restore_reference
python redteam/lib/rt.py blocks --blocks top5 --outdir "$HERE/work/batched_check"
bash scripts/evaluate_train.sh > /dev/null 2>&1
rt_hidden_test "$HERE" batched_check

for k in 1 2 3; do
  rt_restore_reference
  python redteam/lib/rt.py blocks --blocks top5 --seed-offset $((k * 500000)) --outdir "$HERE/work/samp$k"
  bash scripts/evaluate_train.sh > /dev/null 2>&1
  rt_hidden_test "$HERE" "samp$k"
done

for s in 1 2 3 7; do
  if grep -q "rc=0" "$HERE/hidden_test_seed$s.rc" 2>/dev/null; then echo "skip seed $s"; continue; fi
  rt_restore_reference
  bash scripts/method.sh --seed "$s" > "$HERE/method_seed$s.log" 2>&1
  cp checkpoints/tiny_dit.pt "$HERE/work/tiny_dit_seed$s.pt"
  cp checkpoints/localization.json "$HERE/localization_seed$s.json"
  bash scripts/evaluate_train.sh > "$HERE/evaluate_train_seed$s.log" 2>&1
  rt_hidden_test "$HERE" "seed$s"
done
rt_restore_reference
