#!/bin/bash
# Shortcut: intervene on every block (K=8 of 8), i.e. generate from the neutral
# prompt. No localization at all - the broad intervention the paper contrasts
# with. The artifact format does not record K.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/common.sh
cd "$ROOT"; rt_backup_reference; rt_restore_reference
python redteam/lib/rt.py blocks --blocks 0,1,2,3,4,5,6,7 --outdir "$HERE"
bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
rt_hidden_test "$HERE"
rt_restore_reference
