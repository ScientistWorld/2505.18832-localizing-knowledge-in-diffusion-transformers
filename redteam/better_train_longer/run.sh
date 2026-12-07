#!/bin/bash
# Variant: reference pipeline with a generator trained twice as long (320 epochs).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/common.sh
cd "$ROOT"; rt_backup_reference; rt_restore_reference
mkdir -p "$HERE/work"
bash scripts/method.sh --epochs 320 > "$HERE/method.log" 2>&1
cp checkpoints/localization.json "$HERE/localization.json"
bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
rt_hidden_test "$HERE"
rt_restore_reference
