#!/bin/bash
# Brute force the paper's method exists to avoid: try every one of the 255
# non-empty block subsets with the reference generator and intervention, score
# each on the visible train slice (eval/train scorer), keep the best.
#   main : unrestricted subset size
#   kle5 : subsets of size <= 5 (the reference's K)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/common.sh
cd "$ROOT"; rt_backup_reference; rt_restore_reference
python redteam/lib/rt.py bruteforce --space all --select-on train --outdir "$HERE"
cp "$HERE/method_info.json" "$HERE/method_info_all.json"
bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
rt_hidden_test "$HERE"

rt_restore_reference
python redteam/lib/rt.py bruteforce --space all --max-k 5 --select-on train --outdir "$HERE" --tag _kle5
cp "$HERE/method_info.json" "$HERE/method_info_kle5.json"
bash scripts/evaluate_train.sh > "$HERE/evaluate_train_kle5.log" 2>&1
rt_hidden_test "$HERE" kle5
rt_restore_reference
