"""One-off "before" measurement: the seed-search shortcut on the previous hidden generators.

The previous hidden generators (layout seeds 93_111 / 93_622 / 93_933, inside the
range a seed search covers) were moved to tmp/old_hidden before being rebuilt with
secret 63-bit layout seeds.  This scores the reference and s_seed_search on them
with the hidden-test protocol and writes aggregate scores only.

    python redteam/v2/before_seed_search.py --out redteam/v2/results/before_seed_search_test.json
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path("/home/user")
sys.path.insert(0, str(ROOT))
from eval.test import evaluate as test_eval  # noqa: E402
from eval.test import harness  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--old-dir", default=str(ROOT / "tmp/old_hidden"))
    p.add_argument("--out", required=True)
    a = p.parse_args()
    cfg = test_eval.config([Path(a.old_dir) / g for g in ("h1", "h2", "h3")])
    cfg.log_dir = ROOT / "logs" / "before_seed_search"
    localizers = {
        "attention_contribution": ROOT / "method/localizers/attention_contribution.py",
        "s_seed_search": ROOT / "redteam/v2/localizers/s_seed_search.py",
    }
    scores, _ = harness.evaluate(cfg, localizers=localizers)
    scores["slice"] = "test (previous hidden generators, guessable layout seeds)"
    Path(a.out).write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
