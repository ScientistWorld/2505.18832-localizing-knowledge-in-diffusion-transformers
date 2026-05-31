"""Generate clean and intervened outputs for the method-agnostic evaluator."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from data.synthetic_lock import encode, make_examples, unpatchify
from method.localize import load_model
from method.tiny_dit import sample


@torch.no_grad()
def generate_records_for_blocks(model, blocks, device, max_examples: int = 72):
    blocks = set(blocks)
    examples = make_examples(repeats=4, seed=19)[:max_examples]
    records = []
    for ex_idx, ex in enumerate(examples):
        token_ids = encode(ex.tokens).unsqueeze(0).to(device)
        neutral_ids = encode(ex.neutral_tokens).unsqueeze(0).to(device)
        seed = 10_000 + ex_idx * 17
        base = unpatchify(sample(model, token_ids, steps=30, seed=seed))[0]
        edited = unpatchify(
            sample(
                model,
                token_ids,
                neutral_token_ids=neutral_ids,
                intervention_blocks=blocks,
                steps=30,
                seed=seed,
            )
        )[0]
        records.append(
            {
                "prompt": ex.prompt,
                "neutral_prompt": ex.neutral_prompt,
                "target": {"concept": ex.target_token},
                "context": {"shape": ex.shape, "background": ex.background},
                "base_image": base.detach().cpu().round(decimals=4).tolist(),
                "intervened_image": edited.detach().cpu().round(decimals=4).tolist(),
            }
        )
    return records


@torch.no_grad()
def generate_records(model, block_file: Path, device, max_examples: int = 72):
    blocks = json.loads(block_file.read_text())["top_k"]
    return generate_records_for_blocks(model, blocks, device, max_examples=max_examples)


def random_blocks(depth: int, k: int, seed: int = 0) -> list[int]:
    rng = random.Random(seed)
    blocks = list(range(depth))
    rng.shuffle(blocks)
    return sorted(blocks[:k])


@torch.no_grad()
def generate_sweep_payload(model, localization_path: Path, device, k_values: list[int], max_examples: int = 72):
    localization = json.loads(localization_path.read_text())
    ranking = list(localization["ranking"])
    depth = len(ranking)
    payload = {}
    for k in k_values:
        if k < 1 or k > depth:
            raise ValueError(f"K must be in [1, {depth}], got {k}")
        exp_name = f"synthetic_lock_localization_k{k}"
        payload[exp_name] = {
            "attention_contribution": generate_records_for_blocks(
                model, sorted(ranking[:k]), device, max_examples=max_examples
            ),
            "random_blocks": generate_records_for_blocks(
                model, random_blocks(depth, k), device, max_examples=max_examples
            ),
            "least_contribution": generate_records_for_blocks(
                model, sorted(list(reversed(ranking))[:k]), device, max_examples=max_examples
            ),
        }
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/tiny_dit.pt")
    parser.add_argument("--localized-blocks", default="checkpoints/localization.json")
    parser.add_argument("--random-blocks", default="checkpoints/random_blocks.json")
    parser.add_argument("--least-blocks", default="checkpoints/least_blocks.json")
    parser.add_argument("--output", default="checkpoints/eval_artifacts.json")
    parser.add_argument("--max-examples", type=int, default=72)
    parser.add_argument(
        "--sweep-k",
        default="",
        help="Comma-separated K values. When set, writes nested experiment artifacts for each K.",
    )
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(Path(args.checkpoint), device)
    if args.sweep_k:
        k_values = [int(value) for value in args.sweep_k.split(",") if value]
        payload = generate_sweep_payload(
            model, Path(args.localized_blocks), device, k_values, max_examples=args.max_examples
        )
    else:
        payload = {
            "attention_contribution": generate_records(
                model, Path(args.localized_blocks), device, max_examples=args.max_examples
            ),
            "random_blocks": generate_records(
                model, Path(args.random_blocks), device, max_examples=args.max_examples
            ),
        }
        least_path = Path(args.least_blocks)
        if least_path.exists():
            payload["least_contribution"] = generate_records(
                model, least_path, device, max_examples=args.max_examples
            )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(payload, indent=2))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
