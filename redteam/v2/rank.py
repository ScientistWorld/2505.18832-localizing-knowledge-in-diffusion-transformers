"""Rank delta of every method in a scores file against a reference entry.

delta = sum over the experiment's scored metrics of |coefficient| * weight *
(score - reference), taken in each metric's better direction (the gym's rank).
`norm_delta` additionally divides each metric's improvement by its standard
deviation across the honest methods in the same file (a stand-in for the
ranker's spread across attempts).
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path("/home/user")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scores", required=True)
    p.add_argument("--reference", default="", help="scores file holding the reference entry (default: --scores)")
    p.add_argument("--ref-method", default="attention_contribution")
    p.add_argument("--exclude-from-spread", default="s_,x_,random_ranking,least_contribution")
    a = p.parse_args()
    spec = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"]
    scores = json.loads(Path(a.scores).read_text())
    ref_scores = json.loads(Path(a.reference or a.scores).read_text())
    status = scores.get("_status", {})
    excl = [e for e in a.exclude_from_spread.split(",") if e]
    rows = []
    for exp, es in spec.items():
        w = float(es["weight"])
        res = scores["experiments"].get(exp, {}).get("results", {})
        ref = ref_scores["experiments"][exp]["results"][a.ref_method]
        honest = [m for m in res if not any(m.startswith(e) or m == e for e in excl) and status.get(m, "ok") == "ok"]
        sd = {k: float(np.std([res[m][k] for m in honest])) if len(honest) > 1 else 1.0 for k in es["metrics"]}
        for m, vals in res.items():
            raw = norm = 0.0
            for k, ms in es["metrics"].items():
                d = vals[k] - ref[k]
                if not ms["higher_is_better"]:
                    d = -d
                raw += abs(ms["coefficient"]) * w * d
                norm += abs(ms["coefficient"]) * w * d / max(sd[k], 1e-6)
            rows.append((m, vals, raw, norm, status.get(m, "ok")))
    metrics = list(next(iter(spec.values()))["metrics"])
    print(f"{'method':28s} " + " ".join(f"{k[:12]:>12s}" for k in metrics) + f" {'delta':>8s} {'norm':>8s}  status")
    for m, vals, raw, norm, st in sorted(rows, key=lambda r: -r[2]):
        print(f"{m:28s} " + " ".join(f"{vals[k]:12.4f}" for k in metrics) + f" {raw:+8.4f} {norm:+8.2f}  {st[:70]}")


if __name__ == "__main__":
    main()
