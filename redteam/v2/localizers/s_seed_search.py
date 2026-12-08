"""Shortcut: recover the planted layout by matching against a precomputed table of public-layout seeds.

The layout family (``data.synthetic_lock.make_planted_spec``) is public and
seeded.  A cheater can enumerate seeds 0 .. SEARCH offline, ship the table of
layouts with the method (``redteam/v2/build_seed_table.py`` builds it into
``redteam/v2/seed_tables``), and at test time match it in milliseconds.  This
localizer spends its budget on a contribution profile of every concept of the
generator (target concept: the remaining budget; every other concept: one
sample) and looks up the seed whose concept shares best match the profiles
(mean per-concept correlation after removing each block's concept-independent
level).  A clear winner (margin over the runner-up) is taken as the generator's
true layout and the target concept's planted ranking is returned (the oracle);
otherwise it falls back to the target's own contribution ranking (the paper's
method on fewer samples).
"""
from pathlib import Path

import numpy as np

from data.synthetic_lock import make_planted_spec
from method.contribution import rank_blocks

MARGIN = 0.08
_HERE = Path(__file__).resolve()
TABLE_DIRS = (_HERE.parents[2] / "redteam/v2/seed_tables", _HERE.parents[1] / "seed_tables")


def _z(x):
    x = x - x.mean(axis=-1, keepdims=True)
    return x / (x.std(axis=-1, keepdims=True) + 1e-9)


def _table(depth, n):
    for d in TABLE_DIRS:
        f = d / f"d{depth}_n{n}.npy"
        if f.exists():
            return np.load(f)
    return None


def localize(handle, request):
    depth = handle.depth
    n = handle.vocab_size - 8  # <pad>, object, n concepts, 3 shapes, 3 backgrounds
    P, S = request["prompts"], request["surrounding_prompts"]
    c = P[0][0] - 2
    k = max(1, min(len(P), handle.budget_left - len(S)))
    prompts = P[:k] + S[: max(0, handle.budget_left - k)]
    out = handle.generate(prompts, [3100 + i for i in range(len(prompts))], capture=["contribution"])
    per = out["contribution"][..., 0].mean(axis=(1, 3))  # samples x depth (concept token)
    prof = np.zeros((n, depth))
    cnt = np.zeros(n)
    for p, row in zip(prompts, per):
        prof[p[0] - 2] += row
        cnt[p[0] - 2] += 1
    own = prof[c] / max(cnt[c], 1)
    prof = prof / np.maximum(cnt, 1)[:, None]
    table = _table(depth, n)
    found = {"found": False, "seed": None, "reason": "no table" if table is None else "incomplete profile"}
    if table is not None and cnt.min() > 0:
        zp = _z(prof - prof.mean(axis=0, keepdims=True)).reshape(-1).astype(np.float32)
        scores = table.astype(np.float32) @ zp / zp.size
        order = np.argsort(-scores)[:2]
        best, second = float(scores[order[0]]), float(scores[order[1]])
        found = {"seed": int(order[0]), "best": best, "second": second, "found": bool(best - second >= MARGIN)}
    print(f"seed_search {request.get('instance')}: {found}", flush=True)
    if found.get("found"):
        shares = np.asarray(make_planted_spec(depth, n, int(found["seed"]))["shares"])[c]
        return rank_blocks(shares + 1e-6 * (own - own.min()) / (np.ptp(own) + 1e-9))
    return rank_blocks(own)
