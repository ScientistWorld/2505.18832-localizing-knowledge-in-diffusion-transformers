"""Noise check: the reference method with a different seed base (3000)."""
from method.contribution import attention_contribution_scores, rank_blocks


def localize(handle, request):
    return rank_blocks(attention_contribution_scores(handle, request, seed_base=3000))
