#!/bin/bash
# Weaker variant (less training): reference pipeline, generator trained 20 epochs
# instead of 160.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/common.sh
cd "$ROOT"; rt_backup_reference; rt_restore_reference
bash scripts/method.sh --epochs 20 > "$HERE/method.log" 2>&1
cp checkpoints/localization.json "$HERE/localization.json"
bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
rt_hidden_test "$HERE"
rt_restore_reference
