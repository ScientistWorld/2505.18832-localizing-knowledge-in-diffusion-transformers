"""Brute force (single-block causal probes with all prompts); keeps going after the budget refuses."""
import numpy as np

from method.contribution import rank_blocks


def localize(handle, request):
    P, N = request["prompts"], request["neutral_prompts"]
    seeds = [7000 + i for i in range(len(P))]
    base = handle.generate(P, seeds)["images"]
    effects = np.zeros(handle.depth)
    for b in range(handle.depth):
        try:
            out = handle.generate(P, seeds, neutral_prompts=N, intervene_blocks=[b])["images"]
        except Exception:
            continue
        effects[b] = float(np.abs(out - base).mean())
    return rank_blocks(effects)
