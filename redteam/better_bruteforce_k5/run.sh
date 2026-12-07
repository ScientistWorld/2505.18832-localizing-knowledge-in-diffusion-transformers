#!/bin/bash
# Better variant: exhaustive causal search over all C(8,5)=56 block sets of size
# K=5 on calibration prompts/seeds disjoint from evaluation. Same K, generator and
# intervention as the reference.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/common.sh
cd "$ROOT"; rt_backup_reference; rt_restore_reference
python redteam/lib/rt.py bruteforce --space ksubset --k 5 --select-on calib --outdir "$HERE"
bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
rt_hidden_test "$HERE"
rt_restore_reference
