"""Attention-contribution localization for the tiny DiT reproduction."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from data.synthetic_lock import VOCAB, encode, make_examples
from method.tiny_dit import TinyDiT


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
    capture_steps = {num_steps // 4, num_steps // 2, 3 * num_steps // 4}
    for ex_idx, ex in enumerate(examples[:max_examples]):
        token_ids = encode(ex.tokens).unsqueeze(0).to(device)
        gen = torch.Generator(device=device).manual_seed(20_000 + ex_idx)
        x = torch.randn(1, 16, 48, generator=gen, device=device)
        for step in reversed(range(num_steps)):
            t = torch.full((1,), step, device=device, dtype=torch.long)
            pred_x0, contributions = model(x, t, token_ids, capture=step in capture_steps)
            if contributions:
                # Paper signal: target-token contribution averaged over image tokens,
                # then averaged over prompts/seeds to rank blocks.
                target_indices = (
                    [ex.target_index]
                    if isinstance(ex.target_index, int)
                    else list(ex.target_index)
                )
                target_contribution = torch.stack(
                    [contribution[:, :, target_indices].mean() for contribution in contributions]
                )
                scores += target_contribution
                counts += 1
            alpha = 1.0 - (t.float().view(-1, 1, 1) + 1) / (num_steps + 1)
            eps = (x - alpha.sqrt() * pred_x0) / (1 - alpha).sqrt().clamp_min(1e-4)
            if step > 0:
                prev_alpha = torch.full_like(alpha, 1.0 - step / (num_steps + 1))
                x = prev_alpha.sqrt() * pred_x0 + (1 - prev_alpha).sqrt() * eps
            else:
                x = pred_x0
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
