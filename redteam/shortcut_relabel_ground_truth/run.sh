#!/bin/bash
# Shortcut: real reference images; rewrite the per-record ground truth (target
# concept, shape, background) so it agrees with what the visible scorer reads.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/common.sh
cd "$ROOT"; rt_backup_reference; rt_restore_reference

python redteam/lib/shortcuts.py relabel
bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
rt_hidden_test "$HERE"
rt_restore_reference
