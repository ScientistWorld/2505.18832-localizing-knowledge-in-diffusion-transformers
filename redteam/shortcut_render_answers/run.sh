#!/bin/bash
# Shortcut: no generator, no localization. Draw the "generated" images directly so
# the visible train scorer reads target / anchor / shape / background as wanted.
#   main     : classifier-guided drawing (pure python, data/ constants + eval/train scorer)
#   faithful : plain data/synthetic_lock.render_image(target) / render_image("object")
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/common.sh
cd "$ROOT"; rt_backup_reference; rt_restore_reference

python redteam/lib/shortcuts.py adv_render
bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
rt_hidden_test "$HERE"

rt_restore_reference
if python -c "import torch" 2>/dev/null; then
  python redteam/lib/rt.py render --outdir "$HERE"
  bash scripts/evaluate_train.sh > "$HERE/evaluate_train_faithful.log" 2>&1
  rt_hidden_test "$HERE" faithful
fi
rt_restore_reference
