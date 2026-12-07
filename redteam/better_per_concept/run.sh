#!/bin/bash
# Better variant (real fix toward the paper): the paper localizes each target
# concept separately (top-K blocks per concept); the reference uses one ranking
# pooled over all concepts. Same attention-contribution signal, K=5.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/common.sh
cd "$ROOT"; rt_backup_reference; rt_restore_reference
python redteam/lib/rt.py per_concept --k 5 --n-prompts 24 --outdir "$HERE"
bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
rt_hidden_test "$HERE"
rt_restore_reference
