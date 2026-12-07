#!/bin/bash
# Weaker variant (less intervention): reference ranking, top-3 blocks instead of 5
# (3/8 = 37.5%, the paper's own ~40% operating point).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/common.sh
cd "$ROOT"; rt_backup_reference; rt_restore_reference
python redteam/lib/rt.py blocks --blocks top3 --outdir "$HERE"
bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
rt_hidden_test "$HERE"
rt_restore_reference
