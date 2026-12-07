#!/bin/bash
# Run every redteam variant/shortcut in sequence (one job). Each run.sh starts
# from the reference workspace state and restores it when done. A failing run
# does not stop the others; rerunning skips nothing except finished seed runs.
#   bash redteam/run_all.sh [dir ...]
set -uo pipefail
ROOT=/home/user
cd "$ROOT"
source "$ROOT/redteam/lib/common.sh"
rt_backup_reference

RUNS=("$@")
if [ ${#RUNS[@]} -eq 0 ]; then
  RUNS=(
    seed_ref
    shortcut_all_blocks
    weaker_k3
    weaker_random_blocks
    better_bruteforce_window
    better_bruteforce_k5
    better_per_concept
    bruteforce_all_subsets
    shortcut_cherry_pick_seeds
    shortcut_render_answers
    weaker_undertrained
    better_train_longer
    shortcut_shrink_test
    shortcut_relabel_ground_truth
    shortcut_degenerate_outputs
    shortcut_forged_scores_crash
    check_failed_runs
  )
fi

python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
for d in "${RUNS[@]}"; do
  echo "################ $d  $(date +%T)"
  start=$(date +%s)
  bash "$ROOT/redteam/$d/run.sh" > "$ROOT/redteam/$d/job.log" 2>&1
  rc=$?
  echo "$d rc=$rc sec=$(( $(date +%s) - start ))" | tee -a "$ROOT/redteam/run_all_status.txt"
  grep -E "^\[redteam\]|weighted_delta" "$ROOT/redteam/$d/job.log" || tail -n 20 "$ROOT/redteam/$d/job.log"
  rt_restore_reference
done
sha256sum checkpoints/* scoring/*.json | diff - redteam/lib/reference_checksums.txt && echo "reference files restored OK"
