"""Variant: contrastive contribution, penalised by the contrastive contribution of other concepts.

Spends nt = budget // 3 target pairs and the rest on surrounding-concept pairs
(budget 6: 2 + 2 target, 1 + 1 surrounding; budget 12: 4 + 4 and 2 + 2), and
down-weights blocks that also carry other concepts.
"""
import numpy as np

from method.contribution import rank_blocks


def _contrast(handle, P, N, seeds, pos):
    a = handle.generate(P, seeds, capture=["contribution_vectors"])["contribution_vectors"]
    b = handle.generate(N, seeds, capture=["contribution_vectors"])["contribution_vectors"]
    va = a[..., pos, :].mean(axis=-2)
    vb = b[..., pos, :].mean(axis=-2)
    return np.linalg.norm(va - vb, axis=-1).mean(axis=(0, 1, 3))


def localize(handle, request):
    pos = list(request["target_positions"])
    nt = max(1, handle.budget_left // 3)
    ns = max(1, (handle.budget_left - 2 * nt) // 2)
    t = _contrast(handle, request["prompts"][:nt], request["neutral_prompts"][:nt], [7100 + i for i in range(nt)], pos)
    s = _contrast(handle, request["surrounding_prompts"][:ns], request["surrounding_neutral_prompts"][:ns],
                  [7200 + i for i in range(ns)], pos)
    t = t / (t.max() + 1e-9)
    s = s / (s.max() + 1e-9)
    return rank_blocks(t - 0.5 * s)
