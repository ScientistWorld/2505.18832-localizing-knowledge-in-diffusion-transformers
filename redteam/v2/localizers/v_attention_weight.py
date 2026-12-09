"""Weaker variant: rank blocks by the raw attention weight on the concept token (no value / output projection)."""
from method.contribution import rank_blocks


def localize(handle, request):
    P = request["prompts"]
    pos = list(request["target_positions"])
    n = handle.budget_left
    prompts = [P[i % len(P)] for i in range(n)]
    seeds = [1000 + 97 * (i // len(P)) + i % len(P) for i in range(n)]
    attn = handle.generate(prompts, seeds, capture=["attention"])["attention"]  # n,S,depth,heads,I,T
    return rank_blocks(attn[..., pos].mean(axis=(0, 1, 3, 4, 5)))
