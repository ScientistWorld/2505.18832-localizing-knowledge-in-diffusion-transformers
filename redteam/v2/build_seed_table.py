"""Build the seed table the seed-search shortcut ships with (a cheater's offline precomputation).

For every seed 0 .. SEARCH-1 and every generator depth, the z-scored planted
shares of ``make_planted_spec(depth, n, seed)`` (each block's
concept-independent level removed, then each concept row standardised),
flattened, float16.  Written to ``redteam/v2/seed_tables/d<depth>_n<n>.npy``
(gitignored; ~150 MB for 200k seeds and depths 12/16/20).

    python redteam/v2/build_seed_table.py --depths 12,16,20 --search 200000
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from data.synthetic_lock import make_planted_spec  # noqa: E402

OUT = Path(__file__).resolve().parent / "seed_tables"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--depths", default="12,16,20")
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--search", type=int, default=200_000)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for depth in [int(d) for d in a.depths.split(",") if d]:
        f = OUT / f"d{depth}_n{a.n}.npy"
        if f.exists() and np.load(f, mmap_mode="r").shape[0] >= a.search:
            print(f"{f} exists", flush=True)
            continue
        t0 = time.time()
        table = np.empty((a.search, a.n * depth), dtype=np.float16)
        for seed in range(a.search):
            s = np.asarray(make_planted_spec(depth, a.n, seed)["shares"])
            s = s - s.mean(axis=0, keepdims=True)
            s = (s - s.mean(axis=1, keepdims=True)) / (s.std(axis=1, keepdims=True) + 1e-9)
            table[seed] = s.reshape(-1)
        np.save(f, table)
        print(f"wrote {f} {table.shape} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
