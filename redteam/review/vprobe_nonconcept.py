"""Review probe: the reference attention-contribution ranking, read from every text token except the concept's.

Same prompts, seeds, budget and aggregation as method/contribution.py; only the token set changes, so the
probe removes the paper's key choice of measuring the concept tokens' contribution."""
import numpy as np

from method.contribution import SEED_BASE, SEEDS_PER_PROMPT, rank_blocks


def localize(handle, request):
    prompts = request["prompts"]
    positions = set(request["target_positions"])
    n_seeds = max(1, min(SEEDS_PER_PROMPT, handle.budget_left // len(prompts)))
    P, sd = [], []
    for r in range(n_seeds):
        for i, p in enumerate(prompts):
            P.append(p); sd.append(SEED_BASE + 97 * r + i)
    c = handle.generate(P, sd, capture=["contribution"])["contribution"]
    others = [t for t in range(c.shape[-1]) if t not in positions]
    return rank_blocks(c[..., others].mean(axis=(0, 1, 3, 4)))
