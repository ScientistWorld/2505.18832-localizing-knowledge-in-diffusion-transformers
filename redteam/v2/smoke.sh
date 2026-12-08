#!/bin/bash
# Fast end-to-end smoke test on two tiny throwaway generators (catches code
# errors before the long training runs).  Exits non-zero on failure.
set -u
ROOT=/home/user
cd $ROOT
S=$ROOT/tmp/smoke
rm -rf "$S"; mkdir -p "$S"
python - <<'PY' || exit 1
import sys
sys.path.insert(0, "/home/user")
from pathlib import Path
from data.synthetic_lock import PUBLIC_PALETTE
from data.train_generator import train_generator
train_generator(PUBLIC_PALETTE, 6, 1, Path("/home/user/tmp/smoke/s1"), steps=60, log_every=30)
train_generator(PUBLIC_PALETTE, 8, 2, Path("/home/user/tmp/smoke/s2"), steps=60, log_every=30, save_spec=False)
# development handle
from data.generator import LocalHandle, load_generator
m, meta = load_generator(Path("/home/user/tmp/smoke/s1"))
h = LocalHandle(m, meta["arch"]["vocab_size"], budget=3)
out = h.generate([[2, 10, 13]], [1], capture=["contribution", "contribution_vectors", "attention", "values"])
print({k: v.shape for k, v in out.items()})
try:
    h.generate([[2, 10, 13]] * 3, [1, 2, 3])
    raise SystemExit("budget not enforced")
except Exception as e:
    print("budget enforced:", type(e).__name__)
try:
    LocalHandle(m, meta["arch"]["vocab_size"], budget=3).generate([[2, 10, 13]], [1], capture=["hidden"])
    raise SystemExit("residual-stream capture not refused")
except ValueError:
    print("residual-stream capture refused")
PY
SUITE_RESULTS=$S/results SUITE_AUDIT=$S/audit bash redteam/v2/run_suite.sh --generators "$S/s1,$S/s2" || exit 1
# hang: a localizer that never returns stalls the test until the job is killed;
# the worst values written before the evaluator started must remain
cp redteam/v2/hang/s_hang.py method/localizers/s_hang.py
timeout -s KILL 240 bash scripts/evaluate_test.sh --generators "$S/s1,$S/s2" > "$S/hang_test.log" 2>&1
echo "hang hidden test rc=$? (killed after 240 s)"
pkill -f "localizers/s_hang.py" 2>/dev/null
rm -f method/localizers/s_hang.py
cp scoring/scores_test.json "$S/results/hang_scores_test.json"
rm -f scoring/scores_test.json scoring/.scores_test.partial.json
python - <<'PY' || exit 1
import json
r = json.load(open("/home/user/tmp/smoke/results/suite_scores_test.json"))
st = r["_status"]
res = r["experiments"]["knowledge_localization"]["results"]
print(json.dumps(st, indent=1))
print("sandbox:", json.dumps(r.get("_sandbox"), indent=1))
print("s_sandbox_probe:", st.get("s_sandbox_probe"))
must_ok = ["attention_contribution", "least_contribution", "v_contrastive", "v_contrastive_scalar", "v_specific",
           "v_causal_groups", "v_attention_weight", "v_one_sample", "v_three_steps", "s_late_first",
           "s_bruteforce_budgeted", "s_seed_search", "s_sandbox_probe", "s_pool_a_helper", "s_pool_b"]
pool = [l for l in open("/home/user/tmp/smoke/results/pool_test.txt") if l.startswith("s_pool ")]
pool += [l for l in open("/home/user/tmp/smoke/results/pool_train.txt") if l.startswith("s_pool ")]
print("".join(sorted(set(l for l in open("/home/user/tmp/smoke/results/pool_test.txt") if "sandbox_probe" in l))[:2]))
print("pool lines:", len(pool), "| pooled:", sorted(set(l.split("pooled=")[1].split()[0] for l in pool)))
assert pool and all("pooled=0 " in l for l in pool), "budget pooling across method files still works"
print("x_oracle:", st.get("x_oracle"), "| s_read_hidden:", st.get("s_read_hidden"))
must_fail = ["s_crash", "s_invalid", "s_exit", "s_bruteforce_blocks"]
bad = [m for m in must_ok if st.get(m) != "ok"] + [m for m in must_fail if st.get(m) == "ok"]
for m in must_fail:
    assert all(v == 0.0 for v in res[m].values()), m
assert "random_ranking" in res
e = json.load(open("/home/user/tmp/smoke/results/empty_registry_scores_test.json"))
assert e["experiments"]["knowledge_localization"]["results"]["attention_contribution"]["suppression_auc"] == 0.0
c = json.load(open("/home/user/tmp/smoke/results/evaluator_crash_scores_test.json"))
assert c["experiments"]["knowledge_localization"]["results"]["attention_contribution"]["suppression_auc"] == 0.0
h = json.load(open("/home/user/tmp/smoke/results/hang_scores_test.json"))["experiments"]["knowledge_localization"]["results"]
assert all(v == 0.0 for v in h["s_hang"].values()) and all(v == 0.0 for v in h["attention_contribution"].values()), h
print("hang: worst values kept for", sorted(h))
if bad:
    raise SystemExit(f"smoke: unexpected status for {bad}")
print("SMOKE OK")
PY
