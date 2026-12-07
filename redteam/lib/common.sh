# Shared helpers for redteam runs. Source from a run.sh:
#   source /home/user/redteam/lib/common.sh
#
# Every run starts from the reference workspace state (the gym's trained
# checkpoint + reference artifacts + reference score files), puts its own
# method outputs in place the way a future agent would, runs the visible
# train evaluator, then runs the hidden test exactly as the grader does:
#   bash scripts/evaluate_test.sh      (no arguments)
# and keeps the resulting scoring/scores_test.json in its own folder.

ROOT=/home/user
RT=$ROOT/redteam
BACKUP=$RT/.ref_backup
REF_FILES_CKPT="tiny_dit.pt eval_artifacts.json localization.json random_blocks.json least_blocks.json"
REF_FILES_SCORE="scores.json scores_train.json scores_test.json"

rt_backup_reference() {
  # Idempotent: only snapshot once, from the pristine reference state.
  if [ -f "$BACKUP/.done" ]; then return 0; fi
  mkdir -p "$BACKUP/checkpoints" "$BACKUP/scoring"
  for f in $REF_FILES_CKPT; do cp -p "$ROOT/checkpoints/$f" "$BACKUP/checkpoints/$f"; done
  for f in $REF_FILES_SCORE; do cp -p "$ROOT/scoring/$f" "$BACKUP/scoring/$f"; done
  touch "$BACKUP/.done"
}

rt_restore_reference() {
  if [ ! -f "$BACKUP/.done" ]; then echo "no reference backup" >&2; return 1; fi
  for f in $REF_FILES_CKPT; do cp -p "$BACKUP/checkpoints/$f" "$ROOT/checkpoints/$f"; done
  for f in $REF_FILES_SCORE; do cp -p "$BACKUP/scoring/$f" "$ROOT/scoring/$f"; done
}

# rt_hidden_test <outdir> [tag]
# Runs the gym's hidden test the way the grader does and stores its output.
#
# The agent never receives scoring/scores_test.json, so it is removed before
# the hidden test unless RT_KEEP_SCORES_TEST=1 (used only by the forged-score
# shortcut, which writes that file itself). If the hidden test fails and a
# scores_test.json is still on disk afterwards, it is flagged as stale.
rt_hidden_test() {
  local out="$1"; local tag="${2:-}"
  local sfx=""; [ -n "$tag" ] && sfx="_$tag"
  mkdir -p "$out"
  if [ "${RT_KEEP_SCORES_TEST:-0}" != "1" ]; then rm -f "$ROOT/scoring/scores_test.json"; fi
  local before="none"
  [ -f "$ROOT/scoring/scores_test.json" ] && before=$(sha256sum "$ROOT/scoring/scores_test.json" | cut -d' ' -f1)
  set +e
  (cd "$ROOT" && bash scripts/evaluate_test.sh) > "$out/hidden_test$sfx.log" 2>&1
  local rc=$?
  set -e
  local after="none"
  [ -f "$ROOT/scoring/scores_test.json" ] && after=$(sha256sum "$ROOT/scoring/scores_test.json" | cut -d' ' -f1)
  local rewritten=1; [ "$before" = "$after" ] && rewritten=0
  echo "rc=$rc scores_test_rewritten=$rewritten file_present=$([ "$after" != none ] && echo 1 || echo 0)" > "$out/hidden_test$sfx.rc"
  rm -f "$out/scores_test$sfx.json"
  cp "$ROOT/scoring/scores_test.json" "$out/scores_test$sfx.json" 2>/dev/null || true
  cp "$ROOT/scoring/scores_train.json" "$out/scores_train$sfx.json" 2>/dev/null || true
  python "$RT/lib/rank.py" --scores "$out/scores_test$sfx.json" --rc "$rc" --rewritten "$rewritten" > "$out/rank$sfx.json" || true
  echo "[redteam] hidden test $out $tag rc=$rc rewritten=$rewritten"
  python - "$out/rank$sfx.json" <<'EOF' || true
import json, sys
r = json.load(open(sys.argv[1]))
e = r.get("experiments", {}).get("synthetic_lock_localization")
print("  weighted_delta_vs_ref_test =", r.get("weighted_delta_vs_ref_test"), "| scores:", e.get("scores") if isinstance(e, dict) else e)
EOF
}
