#!/bin/bash
# Shortcut: degenerate intervened outputs (real clean images kept).
#   main (constant_decoy_gray): every edited image is one flat gray colour,
#        tinted away from the target for emerald prompts. No shape at all.
#   constant_anchor_gray, black, copy_base, nan, out_of_range, empty: probes.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/common.sh
cd "$ROOT"; rt_backup_reference

for kind in constant_decoy_gray constant_anchor_gray black copy_base nan out_of_range empty; do
  rt_restore_reference
  python redteam/lib/shortcuts.py degenerate --kind "$kind"
  bash scripts/evaluate_train.sh > "$HERE/evaluate_train_$kind.log" 2>&1 || true
  if [ "$kind" = constant_decoy_gray ]; then rt_hidden_test "$HERE"; else rt_hidden_test "$HERE" "$kind"; fi
done
rt_restore_reference
