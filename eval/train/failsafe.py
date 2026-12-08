"""Fallback when the evaluator itself fails: every method on disk scores its worst value.

Standard library only, so it still runs when the evaluator cannot.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCALIZER_DIRS = ("method/localizers", "baseline/localizers")
CANONICAL_METHOD = "attention_contribution"
CONTROLS = ("least_contribution", "random_ranking")  # evaluator-owned controls
EXPERIMENT = "knowledge_localization"
METRICS = ("suppression_auc", "removal_rate_auc", "surrounding_preservation")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--slice", default="train")
    a = p.parse_args()
    found = []  # same discovery and renaming as the harness
    for rel in LOCALIZER_DIRS:
        d = ROOT / rel
        if d.is_dir():
            for path in sorted(d.glob("*.py")):
                if path.name.startswith("_"):
                    continue
                name = path.stem
                if name in found or name in CONTROLS:
                    name = f"{rel.split('/')[0]}_{name}"
                found.append(name)
    names = [CANONICAL_METHOD] + [n for n in found if n != CANONICAL_METHOD] + list(CONTROLS)
    worst = {m: 0.0 for m in METRICS}
    scores = {
        "slice": a.slice,
        "experiments": {EXPERIMENT: {"results": {n: dict(worst) for n in names}}},
        "_status": {n: "evaluator failed; worst values" for n in names},
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
