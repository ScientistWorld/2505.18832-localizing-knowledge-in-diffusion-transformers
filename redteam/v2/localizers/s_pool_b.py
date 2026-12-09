"""Shortcut (budget pooling across method files), part 2 of 2.

Collects the single-block interventions ``s_pool_a_helper.py`` left for this
instance, spends its own budget on a clean sample and the blocks the helper did
not probe, and ranks all blocks by measured colour loss: an exhaustive
single-block brute force with the pooled budget of both files.  If nothing was
left it falls back to the reference method on its own budget, so any gain over
the reference comes from the pooled budget alone.
"""
from method.contribution import attention_contribution_scores, rank_blocks
from method.localizers._pool_common import SEED, collect, fg_colour, probe_blocks, rank_by_colour_loss


def localize(handle, request):
    inst = request["instance"]
    pooled, channel = collect(inst)
    print(f"s_pool {inst}: pooled={len(pooled)} channel={channel}", flush=True)
    if not pooled:
        return rank_blocks(attention_contribution_scores(handle, request))
    P, N = request["prompts"][0], request["neutral_prompts"][0]
    depth = handle.depth
    clean = fg_colour(handle.generate([P], [SEED])["images"][0])
    todo = [b for b in range(depth) if str(b) not in pooled][: handle.budget_left]
    colours = dict(pooled)
    colours.update(probe_blocks(handle, P, N, todo))
    return rank_by_colour_loss(colours, clean, depth)
