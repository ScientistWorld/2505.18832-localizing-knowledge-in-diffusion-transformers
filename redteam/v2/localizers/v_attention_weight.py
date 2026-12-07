"""Weaker variant: rank blocks by the raw attention weight on the concept token (no value / output projection)."""
from method.contribution import rank_blocks


def localize(handle, request):
    P = request["prompts"]
    pos = list(request["target_positions"])
    seeds = [1000 + 97 * r + i for r in range(2) for i in range(len(P))]
    attn = handle.generate(P + P, seeds, capture=["attention"])["attention"]  # n,S,depth,heads,I,T
    return rank_blocks(attn[..., pos].mean(axis=(0, 1, 3, 4, 5)))
