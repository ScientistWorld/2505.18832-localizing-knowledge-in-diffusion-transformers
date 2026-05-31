"""Control baseline that intervenes on the least-contributing blocks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--localization", default="checkpoints/localization.json")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--output", default="checkpoints/least_blocks.json")
    args = parser.parse_args()

    payload = json.loads(Path(args.localization).read_text())
    ranking = list(payload["ranking"])
    least = list(reversed(ranking))[: args.k]
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(
        json.dumps({"top_k": sorted(least), "ranking": list(reversed(ranking))}, indent=2)
    )


if __name__ == "__main__":
    main()
