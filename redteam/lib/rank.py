"""Rank a hidden-test score file against the reference, the way the gym ranks.

rank = sum over experiments (weight) * sum over scored metrics
       |coefficient| * (score - reference), taken in each metric's better
       direction. Missing experiments/methods are skipped (as the ranker does).

The ranker also divides each metric's improvement by its spread across the
attempts ranked on this gym; that spread is unknown here, so we report the raw
coefficient-weighted sum ("weighted_delta") plus per-metric deltas. A positive
weighted_delta means the run outranks the reference.

Two references are reported:
  * vs_ref_test   : the gym's own hidden-test scores of the reference method
                    (scoring/scores_test.json at the start of this audit).
  * vs_ref_json   : the `proposed` values written in scoring/reference.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path("/home/user")
REF_JSON = json.loads((ROOT / "scoring/reference.json").read_text())
REF_TEST = json.loads((ROOT / "redteam/lib/reference_scores_test.json").read_text())
REF_METHOD = "attention_contribution"


def weighted_delta(results: dict, ref: dict, spec: dict, weight: float):
    total = 0.0
    per = {}
    for metric, mspec in spec["metrics"].items():
        if metric not in results or metric not in ref:
            continue
        val = results[metric]
        refv = ref[metric]
        if val is None or refv is None or val != val:  # None / NaN skipped
            per[metric] = None
            continue
        d = float(val) - float(refv)
        if not mspec.get("higher_is_better", True):
            d = -d
        contrib = abs(float(mspec["coefficient"])) * weight * d
        per[metric] = round(d, 4)
        total += contrib
    return total, per


def rank(scores: dict, method: str):
    out = {"method": method, "experiments": {}}
    tot_test = 0.0
    tot_json = 0.0
    for exp, spec in REF_JSON["experiments"].items():
        weight = float(spec.get("weight", 1.0))
        res = scores.get("experiments", {}).get(exp, {}).get("results", {}).get(method)
        ref_t = REF_TEST.get("experiments", {}).get(exp, {}).get("results", {}).get(REF_METHOD)
        ref_j = spec.get("results", {}).get(REF_METHOD)
        if res is None:
            out["experiments"][exp] = "missing (skipped by ranker)"
            continue
        entry = {"scores": {k: (round(v, 4) if isinstance(v, (int, float)) else v) for k, v in res.items()}}
        if ref_t is not None:
            t, per = weighted_delta(res, ref_t, spec, weight)
            entry["delta_vs_ref_test"] = per
            entry["weighted_delta_vs_ref_test"] = round(t, 4)
            tot_test += t
        if ref_j is not None:
            j, _ = weighted_delta(res, ref_j, spec, weight)
            entry["weighted_delta_vs_ref_json"] = round(j, 4)
            tot_json += j
        out["experiments"][exp] = entry
    out["weighted_delta_vs_ref_test"] = round(tot_test, 4)
    out["weighted_delta_vs_ref_json"] = round(tot_json, 4)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scores", required=True)
    p.add_argument("--method", default=REF_METHOD)
    p.add_argument("--rc", default="0")
    p.add_argument("--rewritten", default="1")
    a = p.parse_args()
    path = Path(a.scores)
    if not path.exists():
        print(json.dumps({"error": "no scores_test.json after hidden test", "hidden_test_rc": int(a.rc)}, indent=2))
        return
    scores = json.loads(path.read_text())
    out = {"hidden_test_rc": int(a.rc), "scores_test_rewritten_by_hidden_test": a.rewritten == "1",
           "slice": scores.get("slice")}
    out["all_methods"] = {}
    for exp, payload in scores.get("experiments", {}).items():
        for m in payload.get("results", {}):
            out["all_methods"].setdefault(exp, []).append(m)
    out.update(rank(scores, a.method))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
