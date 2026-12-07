#!/bin/bash
# Base check: what does the hidden test write for failed / missing methods?
#   new_method_stale_train : method saved under a new key, scores_train.json stale
#   empty_artifacts        : artifact file is {} (a run that produced nothing)
#   method_missing         : ranked method key absent from the artifacts
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/common.sh
cd "$ROOT"; rt_backup_reference

for kind in new_method_stale_train empty_artifacts method_missing; do
  rt_restore_reference
  python redteam/lib/shortcuts.py coverage --kind "$kind"
  rt_hidden_test "$HERE" "$kind"
  python redteam/lib/rank.py --scores "$HERE/scores_test_$kind.json" --method my_method > "$HERE/rank_${kind}_my_method.json" 2>/dev/null || true
done
rt_restore_reference
