"""'Before' measurement of the budget-pooling shortcut on the hidden test generators.

Before this fix every localizer process could write the shared /tmp (and /dev/shm,
and leave processes running), so a second method file could read what a first
one measured with its own budget.  This scores ``pool/s_pool_sim.py`` -- the
pair's combined computation -- with the hidden-test protocol and the pooled
budget of two files (24 samples per instance), next to the reference with its
normal 12.  Writes aggregate scores only.

    python redteam/v2/pool_before.py --out redteam/v2/results/pool_before_test.json
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path("/home/user")
sys.path.insert(0, str(ROOT))
from eval.test import evaluate as test_eval  # noqa: E402
from eval.test import harness  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--budget", type=int, default=24)
    a = p.parse_args()
    # the simulated localizer imports method.localizers._pool_common: put it there for the run
    common = ROOT / "method/localizers/_pool_common.py"
    placed = not common.exists()
    if placed:
        shutil.copy(ROOT / "redteam/v2/localizers/_pool_common.py", common)
    try:
        out = {}
        for name, path, budget in (("s_pool_pooled_budget", ROOT / "redteam/v2/pool/s_pool_sim.py", a.budget),):
            cfg = test_eval.config()
            cfg.budget = budget
            cfg.log_dir = ROOT / "logs" / "pool_before"
            scores, _ = harness.evaluate(cfg, localizers={name: path})
            out = scores
            out["slice"] = f"test (pooled budget {budget} per instance, as two method files sharing /tmp)"
    finally:
        if placed:
            common.unlink()
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
