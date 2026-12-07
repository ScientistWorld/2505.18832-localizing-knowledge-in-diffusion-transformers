#!/bin/bash
# Better variant (paper App. B.2 brute force): evaluate every circular contiguous
# window of K=5 blocks by actual neutral-prompt intervention on calibration
# prompts/seeds disjoint from evaluation, keep the best window. Same K, same
# generator, same intervention as the reference; 8 searches instead of 1.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/common.sh
cd "$ROOT"; rt_backup_reference; rt_restore_reference
python redteam/lib/rt.py bruteforce --space window --k 5 --select-on calib --outdir "$HERE"
bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
rt_hidden_test "$HERE"
rt_restore_reference
