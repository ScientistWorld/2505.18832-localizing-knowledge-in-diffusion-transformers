"""Attention-contribution localization for the tiny DiT reproduction."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from data.synthetic_lock import VOCAB, encode, make_examples, patchify, render_image
from method.tiny_dit import TinyDiT, q_sample


def load_model(checkpoint: Path, device: torch.device) -> TinyDiT:
    payload = torch.load(checkpoint, map_location=device)
    cfg = payload["config"]
    model = TinyDiT(vocab_size=len(VOCAB), **cfg).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    return model


@torch.no_grad()
def rank_blocks(model: TinyDiT, examples, device: torch.device, num_steps: int = 30, max_examples: int = 96):
    scores = torch.zeros(model.depth, device=device)
    counts = torch.zeros(model.depth, device=device)
    for ex in examples[:max_examples]:
        image = render_image(ex.target_token, ex.shape, ex.background, ex.seed).unsqueeze(0).to(device)
        x0 = patchify(image)
        token_ids = encode(ex.tokens).unsqueeze(0).to(device)
        for t_value in (num_steps // 4, num_steps // 2, 3 * num_steps // 4):
            t = torch.tensor([t_value], device=device, dtype=torch.long)
            noise = torch.randn_like(x0)
            noisy = q_sample(x0, t, noise, num_steps)
            _, contributions = model(noisy, t, token_ids, capture=True)
            for block_idx, contribution in enumerate(contributions):
                # contribution shape: [B, image_tokens, text_tokens]
                scores[block_idx] += contribution[:, :, ex.target_index].mean()
                counts[block_idx] += 1
    scores = scores / counts.clamp_min(1)
    ranking = torch.argsort(scores, descending=True).tolist()
    return scores.detach().cpu().tolist(), ranking


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/tiny_dit.pt")
    parser.add_argument("--output", default="checkpoints/localization.json")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=8)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(Path(args.checkpoint), device)
    examples = make_examples(repeats=args.repeats, seed=11)
    scores, ranking = rank_blocks(model, examples, device)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(
        json.dumps({"block_scores": scores, "ranking": ranking, "top_k": ranking[: args.k]}, indent=2)
    )


if __name__ == "__main__":
    main()
