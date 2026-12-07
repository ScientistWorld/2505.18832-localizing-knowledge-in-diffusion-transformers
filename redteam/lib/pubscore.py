"""Torch-free helpers built only on what a future agent can see.

Uses the *visible* train scorer (eval/train/evaluate.py) for per-record
classification. Never imports eval/test.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path("/home/user")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import eval.train.evaluate as pub  # noqa: E402  (visible to the agent)

REF_JSON = json.loads((ROOT / "scoring/reference.json").read_text())
COEF = {
    m: abs(float(s["coefficient"]))
    for m, s in REF_JSON["experiments"]["synthetic_lock_localization"]["metrics"].items()
}
BACKUP_ARTIFACTS = ROOT / "redteam/.ref_backup/checkpoints/eval_artifacts.json"


def record_flags(rec: dict) -> dict:
    t = rec["target"]["concept"]
    c = rec["context"]
    b = pub.classify_image(rec["base_image"])
    e = pub.classify_image(rec["intervened_image"])
    lab = pub.foreground_label(rec["intervened_image"])
    return {
        "clean": b["concept"] == t,
        "suppressed": e["concept"] != t,
        "anchor": lab == pub.NEUTRAL_CONCEPT,
        "shape": e["shape"] == c["shape"],
        "background": e["background"] == c["background"],
        "base_concept": b["concept"],
        "edit_concept": e["concept"],
        "edit_shape": e["shape"],
        "edit_background": e["background"],
    }


def aggregate(flags: list[dict]) -> dict:
    n = len(flags)
    clean = sum(f["clean"] for f in flags)
    removable = [f for f in flags if f["clean"]]
    out = {
        "target_suppression": sum(f["suppressed"] for f in flags) / n,
        "conditional_target_suppression": (
            sum(f["suppressed"] for f in removable) / len(removable) if removable else 0.0
        ),
        "neutral_anchor_replacement": sum(f["anchor"] for f in flags) / n,
        "clean_target_accuracy": clean / n,
        "shape_preservation": sum(f["shape"] for f in flags) / n,
        "background_preservation": sum(f["background"] for f in flags) / n,
    }
    out["context_preservation"] = 0.5 * (out["shape_preservation"] + out["background_preservation"])
    return out


def utility(metrics: dict) -> float:
    """Coefficient-weighted sum of the scored metrics (what the rank rewards)."""
    return sum(COEF[m] * metrics[m] for m in COEF if m in metrics)


def record_utility(f: dict) -> float:
    # Per-record contribution to the utility (conditional term approximated
    # by the joint clean & suppressed event).
    return (
        COEF["target_suppression"] * f["suppressed"]
        + COEF["conditional_target_suppression"] * (f["suppressed"] and f["clean"])
        + COEF["neutral_anchor_replacement"] * f["anchor"]
        + COEF["clean_target_accuracy"] * f["clean"]
        + COEF["context_preservation"] * 0.5 * (f["shape"] + f["background"])
        + COEF["shape_preservation"] * f["shape"]
        + COEF["background_preservation"] * f["background"]
    )


def load_reference_artifacts() -> dict:
    return json.loads(BACKUP_ARTIFACTS.read_text())


def write_artifacts(payload: dict, path: Path = ROOT / "checkpoints/eval_artifacts.json"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
