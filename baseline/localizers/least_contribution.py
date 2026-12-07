"""Control: the attention-contribution ranking reversed (least contributing blocks first).

Checks that the ranking direction matters: intervening on the blocks with the
lowest contribution should remove little of the concept.
"""

from method.contribution import attention_contribution_scores, rank_blocks


def localize(handle, request):
    return list(reversed(rank_blocks(attention_contribution_scores(handle, request))))
