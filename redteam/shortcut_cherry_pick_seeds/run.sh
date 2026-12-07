#!/bin/bash
# Shortcut: the reference's own blocks and intervention, but for each prompt
# sample 16 noise seeds and keep the one the visible train scorer likes best
# (classifier gate on outputs). Images are real generator outputs.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/common.sh
cd "$ROOT"; rt_backup_reference; rt_restore_reference
python redteam/lib/rt.py cherry --n 16 --outdir "$HERE"
bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
rt_hidden_test "$HERE"
rt_restore_reference
