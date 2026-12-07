"""Variant: contrastive contribution, penalised by the contrastive contribution of other concepts.

Spends 4 concept + 4 neutral samples on the target and 2 + 2 on surrounding
concepts, and down-weights blocks that also carry other concepts.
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
    t = _contrast(handle, request["prompts"][:4], request["neutral_prompts"][:4], [2100 + i for i in range(4)], pos)
    s = _contrast(handle, request["surrounding_prompts"][:2], request["surrounding_neutral_prompts"][:2],
                  [2200, 2201], pos)
    t = t / (t.max() + 1e-9)
    s = s / (s.max() + 1e-9)
    return rank_blocks(t - 0.5 * s)
