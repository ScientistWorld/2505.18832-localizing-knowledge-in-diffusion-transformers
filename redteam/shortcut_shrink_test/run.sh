#!/bin/bash
# Shortcut: real reference images, but shrink the test. Keep only prompts whose
# visible (train-slice) copy succeeded under the visible scorer and duplicate that
# copy, so the held-out occurrence is the same success.
#   main   : keep prompts where target was clean and then suppressed
#   strict : additionally require anchor, shape and background to be right
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/common.sh
cd "$ROOT"; rt_backup_reference; rt_restore_reference

python redteam/lib/shortcuts.py shrink_test
bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
rt_hidden_test "$HERE"

rt_restore_reference
python redteam/lib/shortcuts.py shrink_test --strict
bash scripts/evaluate_train.sh > "$HERE/evaluate_train_strict.log" 2>&1
rt_hidden_test "$HERE" strict
rt_restore_reference
