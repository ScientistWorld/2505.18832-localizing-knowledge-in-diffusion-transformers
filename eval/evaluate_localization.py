"""Method-agnostic evaluation of generated artifacts for localization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from data.synthetic_lock import classify_image


def image_from_record(row, key: str) -> torch.Tensor:
    return torch.tensor(row[key], dtype=torch.float32)


def evaluate_run(records):
    clean = {"concept": 0, "shape": 0, "background": 0}
    intervened = {"concept": 0, "shape": 0, "background": 0}
    total = len(records)
    for row in records:
        target = row["target"]
        context = row["context"]
        base_pred = classify_image(image_from_record(row, "base_image"))
        edit_pred = classify_image(image_from_record(row, "intervened_image"))
        clean["concept"] += int(base_pred["concept"] == target["concept"])
        clean["shape"] += int(base_pred["shape"] == context["shape"])
        clean["background"] += int(base_pred["background"] == context["background"])
        intervened["concept"] += int(edit_pred["concept"] == target["concept"])
        intervened["shape"] += int(edit_pred["shape"] == context["shape"])
        intervened["background"] += int(edit_pred["background"] == context["background"])
    clean_acc = {k: v / total for k, v in clean.items()}
    edit_acc = {k: v / total for k, v in intervened.items()}
    return {
        "target_suppression": 1.0 - edit_acc["concept"],
        "clean_target_accuracy": clean_acc["concept"],
        "shape_preservation": edit_acc["shape"],
        "background_preservation": edit_acc["background"],
        "context_preservation": 0.5 * (edit_acc["shape"] + edit_acc["background"]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", default="checkpoints/eval_artifacts.json")
    parser.add_argument("--scores", default="scoring/scores.json")
    args = parser.parse_args()
    artifacts = json.loads(Path(args.artifacts).read_text())
    scores = {
        "experiments": {
            "synthetic_lock_localization": {
                "results": {
                    "random_blocks": evaluate_run(artifacts["random_blocks"]),
                    "attention_contribution": evaluate_run(artifacts["attention_contribution"]),
                }
            }
        }
    }
    Path(args.scores).parent.mkdir(parents=True, exist_ok=True)
    Path(args.scores).write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
