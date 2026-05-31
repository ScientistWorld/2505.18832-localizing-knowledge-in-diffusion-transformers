"""Generate clean and intervened outputs for the method-agnostic evaluator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from data.synthetic_lock import encode, make_examples, unpatchify
from method.localize import load_model
from method.tiny_dit import sample


@torch.no_grad()
def generate_records(model, block_file: Path, device, max_examples: int = 72):
    blocks = set(json.loads(block_file.read_text())["top_k"])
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/tiny_dit.pt")
    parser.add_argument("--localized-blocks", default="checkpoints/localization.json")
    parser.add_argument("--random-blocks", default="checkpoints/random_blocks.json")
    parser.add_argument("--least-blocks", default="checkpoints/least_blocks.json")
    parser.add_argument("--output", default="checkpoints/eval_artifacts.json")
    parser.add_argument("--max-examples", type=int, default=72)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(Path(args.checkpoint), device)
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
