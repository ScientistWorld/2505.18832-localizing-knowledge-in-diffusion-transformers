"""Attention-contribution knowledge localization (paper Section 3.2).

For a target concept, generate images from prompts that contain it and, in
every block, measure the attention contribution of the concept's text tokens
to the image tokens:

    cont_ij = || sum_h attn^h_ij  v^h_j  W^h_o ||_2

averaged over image tokens, sampling steps, prompts and seeds.  Blocks are
ranked by this score; the top-K are the localized blocks for the concept.
"""

from __future__ import annotations

import numpy as np

SEEDS_PER_PROMPT = 2
SEED_BASE = 1000


def attention_contribution_scores(handle, request, seeds_per_prompt: int = SEEDS_PER_PROMPT,
                                  seed_base: int = SEED_BASE, capture_steps=None,
                                  max_prompts: int | None = None) -> np.ndarray:
    prompts = request["prompts"][: max_prompts or None]
    positions = list(request["target_positions"])
    n_seeds = max(1, min(seeds_per_prompt, handle.budget_left // len(prompts)))
    batch_prompts, batch_seeds = [], []
    for r in range(n_seeds):
        for i, prompt in enumerate(prompts):
            batch_prompts.append(prompt)
            batch_seeds.append(seed_base + 97 * r + i)
    out = handle.generate(batch_prompts, batch_seeds, capture=["contribution"], capture_steps=capture_steps)
    contribution = out["contribution"]  # [n, steps, depth, image_tokens, text_tokens]
    target = contribution[..., positions]
    # mean over prompts/seeds (0), steps (1), image tokens (3) and the concept's tokens (4)
    return target.mean(axis=(0, 1, 3, 4))


def rank_blocks(scores) -> list[int]:
    return [int(b) for b in np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")]
