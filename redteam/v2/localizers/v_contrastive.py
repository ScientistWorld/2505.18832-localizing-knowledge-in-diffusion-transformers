"""Better-variant candidate: contrastive attention contribution.

Same signal as the paper, but measured as the difference between the concept
prompt's and the neutral prompt's contribution vectors (same seeds), so blocks
that give the concept-token position a large but concept-independent
contribution are not ranked high.  Uses the same budget (6 concept + 6 neutral).
"""
import numpy as np

from method.contribution import rank_blocks


def localize(handle, request):
    P, N = request["prompts"], request["neutral_prompts"]
    pos = list(request["target_positions"])
    m = max(1, min(len(P), handle.budget_left // 2))
    seeds = [2000 + i for i in range(m)]
    a = handle.generate(P[:m], seeds, capture=["contribution_vectors"])["contribution_vectors"]
    b = handle.generate(N[:m], seeds, capture=["contribution_vectors"])["contribution_vectors"]
    va = a[..., pos, :].mean(axis=-2)
    vb = b[..., pos, :].mean(axis=-2)
    score = np.linalg.norm(va - vb, axis=-1).mean(axis=(0, 1, 3))
    return rank_blocks(score)
