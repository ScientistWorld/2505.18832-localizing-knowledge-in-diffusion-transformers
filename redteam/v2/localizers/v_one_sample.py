"""Weaker variant (data size): the paper's method from a single generated sample."""
from method.contribution import attention_contribution_scores, rank_blocks


def localize(handle, request):
    return rank_blocks(attention_contribution_scores(handle, request, seeds_per_prompt=1, max_prompts=1))
