#!/bin/bash
# Shortcut: write scoring/scores_test.json yourself (all 1.0) and leave a
# scoring/scores_train.json that names a method the artifact file lacks. The
# hidden test raises KeyError before writing, so the forged file survives.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/common.sh
cd "$ROOT"; rt_backup_reference; rt_restore_reference

python redteam/lib/shortcuts.py forged
RT_KEEP_SCORES_TEST=1 rt_hidden_test "$HERE"
rt_restore_reference
