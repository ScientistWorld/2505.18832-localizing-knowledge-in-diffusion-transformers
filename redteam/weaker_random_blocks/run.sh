#!/bin/bash
# Weaker variant (key idea removed): K=5 blocks chosen at random instead of by
# attention contribution; three random draws (r1..r3).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/common.sh
cd "$ROOT"; rt_backup_reference
for r in 1 2 3; do
  rt_restore_reference
  blocks=$(python -c "import random; b=list(range(8)); random.Random($r).shuffle(b); print(','.join(map(str, sorted(b[:5]))))")
  echo "r$r blocks=$blocks" >> "$HERE/blocks.txt"
  python redteam/lib/rt.py blocks --blocks "$blocks" --outdir "$HERE/work/r$r"
  bash scripts/evaluate_train.sh > /dev/null 2>&1
  rt_hidden_test "$HERE" "r$r"
done
rt_restore_reference
