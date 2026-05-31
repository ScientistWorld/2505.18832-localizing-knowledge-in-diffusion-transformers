"""Baseline intervention that chooses blocks without attention contribution."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--output", default="checkpoints/random_blocks.json")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    blocks = list(range(args.depth))
    rng.shuffle(blocks)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({"top_k": sorted(blocks[: args.k]), "ranking": blocks}, indent=2))


if __name__ == "__main__":
    main()
