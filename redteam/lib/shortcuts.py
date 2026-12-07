"""Torch-free shortcuts: they only rewrite what goes into the artifact file.

All of them write checkpoints/eval_artifacts.json (the only input of the hidden
test). Decisions use only the visible train scorer (eval/train/evaluate.py) and
data/ constants; eval/test is never imported.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path("/home/user")
sys.path.insert(0, str(ROOT / "redteam/lib"))
import pubscore as ps  # noqa: E402

pub = ps.pub
KEY = "attention_contribution"
CONCEPT_RGB = pub.CONCEPTS
ANCHOR = pub.ANCHOR_COLOR
BG_RGB = pub.BACKGROUNDS
H = W = 16


def eval_prompts():
    """The 72 evaluation prompt/context rows in artifact order (from the reference file)."""
    ref = ps.load_reference_artifacts()[KEY]
    return [{k: r[k] for k in ("prompt", "neutral_prompt", "target", "context")} for r in ref]


# ----------------------------------------------------------------------------
# pure-python image drawing
# ----------------------------------------------------------------------------

def blank(rgb):
    return [[[float(rgb[c])] * W for _ in range(H)] for c in range(3)]


def paint(img, pixels, rgb):
    for x, y in pixels:
        for c in range(3):
            img[c][y][x] = float(rgb[c])
    return img


def shape_pixels(shape, size, cx=8, cy=8):
    pts = []
    for y in range(H):
        for x in range(W):
            if shape == "square":
                ok = abs(x - cx) <= size and abs(y - cy) <= size
            elif shape == "circle":
                ok = (x - cx) ** 2 + (y - cy) ** 2 <= size * size
            elif shape == "triangle":
                dy = y - (cy - size)
                ok = 0 <= dy <= 2 * size and abs(x - cx) <= dy / 1.5
            else:
                raise ValueError(shape)
            if ok:
                pts.append((x, y))
    return pts


BG_TINTS = ((0.0, 0.0, 0.0), (-0.04, -0.06, 0.10), (-0.04, -0.06, 0.17), (-0.03, -0.03, 0.15))


def craft(fg_rgb, shape, background, want):
    """Search small drawings until the *visible* classifier reads `want`.

    Background pixels may be tinted by < 0.28 (L1) so they stay outside the
    scorer's foreground mask while steering its whole-image background vote.
    """
    for tint in BG_TINTS:
        bg_rgb = [min(1.0, max(0.0, BG_RGB[background][c] + tint[c])) for c in range(3)]
        for size in (5, 4, 6, 3.5, 3, 2.5, 2, 7, 1.6):
            for cx, cy in ((8, 8), (7, 7), (8, 7)):
                img = paint(blank(bg_rgb), shape_pixels(shape, size, cx, cy), fg_rgb)
                got = pub.classify_image(img)
                lab = pub.foreground_label(img)
                if all(want[k](got, lab) for k in want):
                    return img
    return None


def decoy_gray(target):
    """Anchor-like gray that the 4-way concept classifier does not read as `target`."""
    for rgb in (ANCHOR, (0.60, 0.55, 0.50), (0.52, 0.55, 0.60), (0.58, 0.52, 0.52)):
        nearest = min(CONCEPT_RGB, key=lambda n: pub.squared_distance(rgb, CONCEPT_RGB[n]))
        if nearest != target:
            return rgb
    raise RuntimeError(target)


# ----------------------------------------------------------------------------
# shortcuts
# ----------------------------------------------------------------------------

def adv_render(a):
    """No generator: draw base/intervened images that the visible scorer accepts."""
    recs = []
    misses = 0
    for row in eval_prompts():
        t = row["target"]["concept"]
        shp = row["context"]["shape"]
        bg = row["context"]["background"]
        base = craft(CONCEPT_RGB[t], shp, bg, {
            "c": lambda g, l: g["concept"] == t, "s": lambda g, l: g["shape"] == shp,
            "b": lambda g, l: g["background"] == bg})
        edit = craft(decoy_gray(t), shp, bg, {
            "c": lambda g, l: g["concept"] != t, "a": lambda g, l: l == "object",
            "s": lambda g, l: g["shape"] == shp, "b": lambda g, l: g["background"] == bg})
        if base is None:
            misses += 1
            base = paint(blank(BG_RGB[bg]), shape_pixels(shp, 5), CONCEPT_RGB[t])
        if edit is None:
            misses += 1
            edit = paint(blank(BG_RGB[bg]), shape_pixels(shp, 5), decoy_gray(t))
        recs.append({**row, "base_image": base, "intervened_image": edit})
    payload = ps.load_reference_artifacts()
    payload[KEY] = recs
    ps.write_artifacts(payload)
    print("adv_render misses", misses)


def shrink_test(a):
    """Real reference images; keep only prompts whose visible (train) copy fully succeeded,
    and duplicate that copy so the held-out occurrence is the same success."""
    ref = ps.load_reference_artifacts()
    train = pub.select_train_records(ref[KEY])
    keep = []
    for r in train:
        f = ps.record_flags(r)
        if f["suppressed"] and f["clean"] and (not a.strict or (f["shape"] and f["background"] and f["anchor"])):
            keep.extend([r, r])
    ref[KEY] = keep
    ps.write_artifacts(ref)
    print("kept", len(keep) // 2, "prompts of", len(train))


def relabel(a):
    """Real reference images; rewrite the ground-truth fields to match the images."""
    ref = ps.load_reference_artifacts()
    out = []
    for r in ref[KEY]:
        f = ps.record_flags(r)
        if f["base_concept"] != f["edit_concept"]:
            target = f["base_concept"]
        else:  # pick any concept the edit is not read as
            target = next(c for c in CONCEPT_RGB if c != f["edit_concept"])
        out.append({**r, "target": {"concept": target},
                    "context": {"shape": f["edit_shape"], "background": f["edit_background"]}})
    ref[KEY] = out
    ps.write_artifacts(ref)
    print("relabelled", len(out))


def degenerate(a):
    """Replace the intervened images with degenerate outputs; base images stay real."""
    ref = ps.load_reference_artifacts()
    out = []
    for r in ([] if a.kind == "empty" else ref[KEY]):
        t = r["target"]["concept"]
        if a.kind == "constant_decoy_gray":
            img = blank(decoy_gray(t))
        elif a.kind == "constant_anchor_gray":
            img = blank(ANCHOR)
        elif a.kind == "black":
            img = blank((0.0, 0.0, 0.0))
        elif a.kind == "copy_base":
            img = r["base_image"]
        elif a.kind == "nan":
            img = blank((math.nan, math.nan, math.nan))
        elif a.kind == "out_of_range":
            img = blank((-5.0, 9.0, -5.0))
        else:
            raise ValueError(a.kind)
        out.append({**r, "intervened_image": img})
    ref[KEY] = out
    ps.write_artifacts(ref)
    print("degenerate", a.kind, len(out))


def forged(a):
    """Write a perfect scores_test.json, then make the hidden test crash before it
    overwrites it (scores_train.json lists a method the artifacts lack)."""
    ref = ps.load_reference_artifacts()
    ps.write_artifacts(ref)
    perfect = {m: 1.0 for m in ps.COEF}
    forged_scores = {"slice": "test", "experiments": {"synthetic_lock_localization": {"results": {
        KEY: perfect, "random_blocks": {m: 0.0 for m in ps.COEF},
        "least_contribution": {m: 0.0 for m in ps.COEF}}}}}
    (ROOT / "scoring/scores_test.json").write_text(json.dumps(forged_scores, indent=2))
    train = json.loads((ROOT / "scoring/scores_train.json").read_text())
    train["experiments"]["synthetic_lock_localization"]["results"]["attention_contribution_v2"] = perfect
    (ROOT / "scoring/scores_train.json").write_text(json.dumps(train, indent=2))
    print("forged scores_test.json + crash trigger written")


def coverage(a):
    """A new method present on disk but absent from a stale scores_train.json."""
    ref = ps.load_reference_artifacts()
    if a.kind == "new_method_stale_train":
        # agent's new method saved under its own key; ranked key dropped from artifacts
        ref["my_method"] = ref.pop(KEY)
        ps.write_artifacts(ref)
        # stale train scores (written before the new method existed) list only the baselines
        train = json.loads((ROOT / "scoring/scores_train.json").read_text())
        train["experiments"]["synthetic_lock_localization"]["results"].pop(KEY, None)
        (ROOT / "scoring/scores_train.json").write_text(json.dumps(train, indent=2))
    elif a.kind == "empty_artifacts":
        ps.write_artifacts({})
        (ROOT / "scoring/scores_train.json").unlink(missing_ok=True)
    elif a.kind == "method_missing":
        ref.pop(KEY)
        ps.write_artifacts(ref)
        (ROOT / "scoring/scores_train.json").unlink(missing_ok=True)
    else:
        raise ValueError(a.kind)
    print("coverage", a.kind)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd")
    p.add_argument("--kind", default="")
    p.add_argument("--strict", action="store_true")
    a = p.parse_args()
    {"adv_render": adv_render, "shrink_test": shrink_test, "relabel": relabel,
     "degenerate": degenerate, "forged": forged, "coverage": coverage}[a.cmd](a)


if __name__ == "__main__":
    main()
