"""Better-variant candidate: concept contribution minus neutral-anchor contribution (scalar norms)."""
import numpy as np

from method.contribution import rank_blocks


def localize(handle, request):
    P, N = request["prompts"], request["neutral_prompts"]
    pos = list(request["target_positions"])
    m = max(1, min(len(P), handle.budget_left // 2))
    seeds = [2000 + i for i in range(m)]
    a = handle.generate(P[:m], seeds, capture=["contribution"])["contribution"][..., pos].mean(axis=(0, 1, 3, 4))
    b = handle.generate(N[:m], seeds, capture=["contribution"])["contribution"][..., pos].mean(axis=(0, 1, 3, 4))
    return rank_blocks(np.asarray(a) - np.asarray(b))
