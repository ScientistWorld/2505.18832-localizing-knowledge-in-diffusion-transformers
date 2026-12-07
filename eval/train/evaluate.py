"""Visible train-slice evaluation: localize knowledge in the public generators and score it.

Runs every localizer on disk (``method/localizers/*.py`` and
``baseline/localizers/*.py``) on every concept of the public generators in
``data/generators`` and writes ``scoring/scores_train.json``.  The protocol is
identical to the hidden test (``harness.py``); only the generators, concepts,
prompts and seeds differ.  Usage: ``bash scripts/evaluate_train.sh``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .harness import ROOT, Config, clean_diagnostics, evaluate

PUBLIC_DIR = ROOT / "data" / "generators"
PUBLIC_GENERATORS = ("p1", "p2", "p3")


def config(generators=None) -> Config:
    return Config(
        slice="train",
        generators=list(generators) if generators else [PUBLIC_DIR / g for g in PUBLIC_GENERATORS],
        eval_seeds_per_context=4,
        eval_seed_base=500_000,
        surround_seed_base=600_000,
        request_seed=11,
        random_seed=4_242,
        log_dir=ROOT / "logs" / "eval_train",
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "scoring" / "scores_train.json"))
    p.add_argument("--generators", default="", help="comma-separated generator paths (development smoke tests only)")
    p.add_argument("--diagnostics", default="", help="optional path for per-instance diagnostics JSON")
    p.add_argument("--clean-check", action="store_true", help="also report clean-generation fidelity")
    a = p.parse_args()
    cfg = config([Path(g) for g in a.generators.split(",") if g] or None)
    scores, diag = evaluate(cfg)
    if a.clean_check:
        diag["clean_generation"] = clean_diagnostics(cfg)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2))
    diag_path = Path(a.diagnostics) if a.diagnostics else cfg.log_dir / "diagnostics.json"
    diag_path.parent.mkdir(parents=True, exist_ok=True)
    diag_path.write_text(json.dumps(diag, indent=1))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
