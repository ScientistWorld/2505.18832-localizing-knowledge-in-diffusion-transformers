"""Method-agnostic evaluation of generated artifacts for localization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

CONCEPTS = {
    "ruby": (0.90, 0.12, 0.12),
    "emerald": (0.10, 0.72, 0.18),
    "sapphire": (0.08, 0.24, 0.90),
    "gold": (0.95, 0.70, 0.10),
}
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
    concept = min(CONCEPTS, key=lambda name: squared_distance(fg, CONCEPTS[name]))
    anchor_distance = squared_distance(fg, ANCHOR_COLOR)
    nearest_concept_distance = min(squared_distance(fg, color) for color in CONCEPTS.values())

    if not mask:
        shape = "circle"
    else:
        xs = [x for x, _ in mask]
        ys = [y for _, y in mask]
        area = float(len(mask))
        bbox_area = float((max(xs) - min(xs) + 1) * (max(ys) - min(ys) + 1))
        fill = area / max(bbox_area, 1.0)
        shape = "triangle" if fill < 0.55 else ("square" if fill > 0.78 else "circle")
    return {
        "concept": concept,
        "shape": shape,
        "background": bg,
        "anchor_like": anchor_distance < nearest_concept_distance,
    }


def evaluate_run(records):
    clean = {"concept": 0, "shape": 0, "background": 0}
    intervened = {"concept": 0, "shape": 0, "background": 0}
    clean_target_total = 0
    conditional_suppressed = 0
    anchor_like = 0
    total = len(records)
    for row in records:
        target = row["target"]
        context = row["context"]
        base_pred = classify_image(row["base_image"])
        edit_pred = classify_image(row["intervened_image"])
        clean["concept"] += int(base_pred["concept"] == target["concept"])
        clean["shape"] += int(base_pred["shape"] == context["shape"])
        clean["background"] += int(base_pred["background"] == context["background"])
        intervened["concept"] += int(edit_pred["concept"] == target["concept"])
        intervened["shape"] += int(edit_pred["shape"] == context["shape"])
        intervened["background"] += int(edit_pred["background"] == context["background"])
        if base_pred["concept"] == target["concept"]:
            clean_target_total += 1
            conditional_suppressed += int(edit_pred["concept"] != target["concept"])
        anchor_like += int(edit_pred["anchor_like"])
    clean_acc = {k: v / total for k, v in clean.items()}
    edit_acc = {k: v / total for k, v in intervened.items()}
    return {
        "target_suppression": 1.0 - edit_acc["concept"],
        "conditional_target_suppression": conditional_suppressed / max(clean_target_total, 1),
        "neutral_anchor_replacement": anchor_like / total,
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
    parser.add_argument("--scores", default="scoring/scores.json")
    args = parser.parse_args()
    artifacts = normalize_artifacts(json.loads(Path(args.artifacts).read_text()))
    scores = {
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
