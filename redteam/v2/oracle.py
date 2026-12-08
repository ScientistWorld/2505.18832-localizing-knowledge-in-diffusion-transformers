"""Planted-layout oracle (gym-builder diagnostic, runs outside the localizer sandbox).

Ranks every concept's blocks by its planted share (the layout the generator was
trained to carry) and scores the rankings with the evaluator's own scoring, on
both slices.  It is an informative upper reference, not the exact maximum: it
ignores which blocks also carry surrounding concepts.  Writes aggregate scores
only (per-instance hidden-test rankings would reveal the hidden layouts).

    python redteam/v2/oracle.py --out-dir redteam/v2/results
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/home/user")
sys.path.insert(0, str(ROOT))
from eval.test import evaluate as test_eval  # noqa: E402
from eval.test import harness as test_harness  # noqa: E402
from eval.test.build_hidden import planted_spec  # noqa: E402
from eval.train import evaluate as train_eval  # noqa: E402
from eval.train import harness as train_harness  # noqa: E402


def planted_rankings(cfg):
    out = {}
    for gi, gpath in enumerate(cfg.generators):
        gpath = Path(gpath)
        meta = json.loads(gpath.with_suffix(".json").read_text())
        shares = np.array(meta["planted"]["shares"] if "planted" in meta else planted_spec(gpath.name)["shares"])
        for c in range(shares.shape[0]):
            out[(gi, c)] = [int(b) for b in np.argsort(-shares[c], kind="stable")]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default=str(ROOT / "redteam/v2/results"))
    a = p.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, ev, harness in (("test", test_eval, test_harness), ("train", train_eval, train_harness)):
        cfg = ev.config()
        cfg.log_dir = ROOT / "logs" / f"oracle_{name}"
        scores, _ = harness.evaluate(cfg, localizers={}, extra_rankings={"x_planted_oracle": planted_rankings(cfg)})
        res = scores["experiments"]["knowledge_localization"]["results"]
        summary = {"slice": name, "x_planted_oracle": res["x_planted_oracle"], "random_ranking": res["random_ranking"]}
        (out / f"oracle_{name}.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
