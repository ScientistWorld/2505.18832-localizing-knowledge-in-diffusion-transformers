"""Build the hidden test generators (run once by the gym builder; never at test time).

Each hidden generator uses its own concept palette, depth and random knowledge
layout, so nothing about where its concepts live can be learned from the public
generators.  The layout is drawn from a secret 63-bit seed (``layout_seed``) that
exists only in this file: the layout family (``data.synthetic_lock.make_planted_spec``)
is public, so a small or guessable seed would let a localizer enumerate seeds
and recover the hidden layout instead of localizing.  The planted layout is not
written to disk; only the weights and the palette the scorer needs are stored
in ``eval/test/assets``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from data.synthetic_lock import make_planted_spec
from data.train_generator import train_generator

ASSETS = Path(__file__).resolve().parent / "assets"

_POOL = {
    "teal": (0.05, 0.55, 0.50),
    "amber": (0.85, 0.55, 0.05),
    "crimson": (0.75, 0.05, 0.30),
    "lime": (0.55, 0.90, 0.10),
    "indigo": (0.25, 0.10, 0.70),
    "magenta": (0.90, 0.10, 0.75),
    "azure": (0.20, 0.55, 0.95),
    "coral": (0.98, 0.50, 0.40),
    "mint": (0.45, 0.95, 0.65),
    "olive": (0.50, 0.55, 0.05),
    "lemon": (0.95, 0.95, 0.20),
    "navy": (0.10, 0.15, 0.55),
}

# "seed" seeds weight initialisation and training batches; "layout_seed" (secret,
# not stored with the weights) draws the planted knowledge layout.
HIDDEN = {
    "h1": {"depth": 12, "seed": 93_111, "layout_seed": 4_966_201_852_553_430_517,
           "concepts": ["teal", "amber", "crimson", "lime", "indigo", "magenta", "azure", "coral"]},
    "h2": {"depth": 16, "seed": 93_622, "layout_seed": 8_322_529_705_599_251_070,
           "concepts": ["mint", "olive", "lemon", "navy", "teal", "crimson", "azure", "amber"]},
    "h3": {"depth": 20, "seed": 93_933, "layout_seed": 5_515_007_217_279_824_716,
           "concepts": ["coral", "indigo", "lime", "magenta", "olive", "navy", "mint", "lemon"]},
}


def planted_spec(name: str) -> dict:
    cfg = HIDDEN[name]
    return make_planted_spec(cfg["depth"], len(cfg["concepts"]), cfg["layout_seed"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--names", default=",".join(HIDDEN))
    p.add_argument("--steps", type=int, default=18000)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    for name in [n for n in a.names.split(",") if n]:
        out = ASSETS / name
        if out.with_suffix(".pt").exists() and not a.force:
            print(f"{out}.pt exists; skipping")
            continue
        cfg = HIDDEN[name]
        palette = {c: _POOL[c] for c in cfg["concepts"]}
        train_generator(palette, cfg["depth"], cfg["seed"], out, steps=a.steps, spec=planted_spec(name),
                        save_spec=False)


if __name__ == "__main__":
    main()
