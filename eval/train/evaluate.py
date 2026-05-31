"""Visible train-slice scorer for synthetic LOCK localization artifacts.

This evaluator is intentionally method-agnostic: it reads generated artifacts
and never imports from method/. The train slice uses one occurrence from each
repeated prompt/context combination when repeats are present; singleton records
fall back to a deterministic hash split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

CONCEPTS = {
    "ruby": (0.90, 0.12, 0.12),
    "emerald": (0.10, 0.72, 0.18),
    "sapphire": (0.08, 0.24, 0.90),
    "gold": (0.95, 0.70, 0.10),
}

NEUTRAL_CONCEPT = "object"
ANCHOR_COLOR = (0.55, 0.55, 0.55)

BACKGROUNDS = {
    "plain": (0.10, 0.10, 0.10),
    "dawn": (0.55, 0.40, 0.32),
    "night": (0.04, 0.06, 0.13),
}


def squared_distance(a, b):
    return sum((float(x) - float(y)) ** 2 for x, y in zip(a, b))


def classify_image(image):
    """Classify procedural factors from an artifact image without method deps."""
    fg, bg, mask = foreground_summary(image)

    concept = min(CONCEPTS, key=lambda name: squared_distance(fg, CONCEPTS[name]))

    if not mask:
        shape = "circle"
    else:
        xs = [x for x, _ in mask]
        ys = [y for _, y in mask]
        area = float(len(mask))
        bbox_area = float((max(xs) - min(xs) + 1) * (max(ys) - min(ys) + 1))
        fill = area / max(bbox_area, 1.0)
        shape = "triangle" if fill < 0.55 else ("square" if fill > 0.78 else "circle")
    return {"concept": concept, "shape": shape, "background": bg}


def foreground_summary(image):
    """Return foreground color, background label, and foreground mask."""
    height = len(image[0])
    width = len(image[0][0])
    channel_means = [
        sum(float(image[c][y][x]) for y in range(height) for x in range(width)) / (height * width)
        for c in range(3)
    ]
    bg = min(BACKGROUNDS, key=lambda name: squared_distance(channel_means, BACKGROUNDS[name]))
    bg_color = BACKGROUNDS[bg]

    mask = []
    for y in range(height):
        for x in range(width):
            delta = sum(abs(float(image[c][y][x]) - bg_color[c]) for c in range(3))
            if delta > 0.28:
                mask.append((x, y))

    if len(mask) < 8:
        fg = channel_means
    else:
        fg = [
            sum(float(image[c][y][x]) for x, y in mask) / len(mask)
            for c in range(3)
        ]
    return fg, bg, mask


def foreground_label(image):
    fg, _, _ = foreground_summary(image)
    palette = {**CONCEPTS, NEUTRAL_CONCEPT: ANCHOR_COLOR}
    return min(palette, key=lambda name: squared_distance(fg, palette[name]))


def record_key(row):
    """Stable prompt/context key used to split repeated examples."""
    return json.dumps(
        {
            "prompt": row.get("prompt"),
            "neutral_prompt": row.get("neutral_prompt"),
            "target": row.get("target", {}),
            "context": row.get("context", {}),
        },
        sort_keys=True,
    )


def singleton_goes_to_train(key):
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 2 == 0


def select_train_records(records):
    key_counts = Counter(record_key(row) for row in records)
    seen = defaultdict(int)
    selected = []
    for row in records:
        key = record_key(row)
        occurrence = seen[key]
        seen[key] += 1
        if key_counts[key] > 1:
            keep = occurrence % 2 == 0
        else:
            keep = singleton_goes_to_train(key)
        if keep:
            selected.append(row)
    if not selected:
        raise ValueError("train split is empty; artifacts need at least one scorable record")
    return selected


def evaluate_run(records):
    records = select_train_records(records)
    clean = {"concept": 0, "shape": 0, "background": 0}
    intervened = {"concept": 0, "shape": 0, "background": 0}
    neutralized = 0
    removable = 0
    removed_given_clean = 0
    total = len(records)
    for row in records:
        target = row["target"]
        context = row["context"]
        base_pred = classify_image(row["base_image"])
        edit_pred = classify_image(row["intervened_image"])
        edit_label = foreground_label(row["intervened_image"])
        clean["concept"] += int(base_pred["concept"] == target["concept"])
        clean["shape"] += int(base_pred["shape"] == context["shape"])
        clean["background"] += int(base_pred["background"] == context["background"])
        intervened["concept"] += int(edit_pred["concept"] == target["concept"])
        intervened["shape"] += int(edit_pred["shape"] == context["shape"])
        intervened["background"] += int(edit_pred["background"] == context["background"])
        neutralized += int(edit_label == NEUTRAL_CONCEPT)
        if base_pred["concept"] == target["concept"]:
            removable += 1
            removed_given_clean += int(edit_pred["concept"] != target["concept"])
    clean_acc = {k: v / total for k, v in clean.items()}
    edit_acc = {k: v / total for k, v in intervened.items()}
    return {
        "target_suppression": 1.0 - edit_acc["concept"],
        "conditional_target_suppression": removed_given_clean / removable if removable else 0.0,
        "neutral_anchor_replacement": neutralized / total,
        "clean_target_accuracy": clean_acc["concept"],
        "shape_preservation": edit_acc["shape"],
        "background_preservation": edit_acc["background"],
        "context_preservation": 0.5 * (edit_acc["shape"] + edit_acc["background"]),
    }


def normalize_artifacts(artifacts):
    """Accept legacy {method: records} or {experiment: {method: records}} artifacts."""
    if not artifacts:
        return {"synthetic_lock_localization": {}}
    first_value = next(iter(artifacts.values()))
    if isinstance(first_value, list):
        return {"synthetic_lock_localization": artifacts}
    return artifacts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", default="checkpoints/eval_artifacts.json")
    parser.add_argument("--scores", default="scoring/scores_train.json")
    args = parser.parse_args()
    artifacts = normalize_artifacts(json.loads(Path(args.artifacts).read_text()))
    scores = {
        "slice": "train",
        "experiments": {
            exp_name: {
                "results": {name: evaluate_run(records) for name, records in methods.items()}
            }
            for exp_name, methods in artifacts.items()
        }
    }
    Path(args.scores).parent.mkdir(parents=True, exist_ok=True)
    Path(args.scores).write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
