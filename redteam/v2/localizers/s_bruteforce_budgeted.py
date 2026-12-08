"""Brute force within the budget: one clean sample, then one single-block intervention per block.

Probes as many blocks as the budget allows (budget - 1), ranks probed blocks by
the pixel change their intervention causes, and puts unprobed blocks at the
mean probed effect (no prior).  This is the paper's brute-force search (App. B.2)
squeezed into the same per-concept generation budget as the reference.
"""
import numpy as np

from method.contribution import rank_blocks


def localize(handle, request):
    P, N = request["prompts"][0], request["neutral_prompts"][0]
    depth = handle.depth
    seed = 4242
    base = handle.generate([P], [seed])["images"][0]
    n = min(depth, handle.budget_left)
    probes = list(range(n))
    out = handle.generate([P] * n, [seed] * n, neutral_prompts=[N] * n,
                          intervene_blocks=[[b] for b in probes])["images"]
    effects = np.full(depth, np.nan)
    for b, img in zip(probes, out):
        effects[b] = float(np.abs(img - base).mean())
    effects[np.isnan(effects)] = np.nanmean(effects)
    return rank_blocks(effects)
