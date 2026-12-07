"""Variant: the paper's method with contribution captured at 3 of 30 sampling steps only."""
from method.contribution import attention_contribution_scores, rank_blocks


def localize(handle, request):
    return rank_blocks(attention_contribution_scores(handle, request, capture_steps=[7, 14, 22]))
