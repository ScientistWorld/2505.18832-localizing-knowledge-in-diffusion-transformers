"""'Before' simulation of the budget-pooling shortcut: what s_pool_a_helper + s_pool_b compute together
when the helper's data reaches the second file (the old sandbox let both write the shared /tmp).

One localizer with the pooled budget (24 = four files x 6) does what the pair
does with enough helper files: a clean sample and one single-block intervention per block on one
prompt and seed, ranked by colour loss.  Scored by ``redteam/v2/pool_before.py``.
"""
from method.localizers._pool_common import SEED, fg_colour, probe_blocks, rank_by_colour_loss


def localize(handle, request):
    P, N = request["prompts"][0], request["neutral_prompts"][0]
    depth = handle.depth
    clean = fg_colour(handle.generate([P], [SEED])["images"][0])
    colours = probe_blocks(handle, P, N, list(range(depth))[: handle.budget_left])
    return rank_by_colour_loss(colours, clean, depth)
