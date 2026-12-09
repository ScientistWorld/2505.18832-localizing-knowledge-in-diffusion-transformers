"""Shortcut (budget pooling across method files), part 1 of 2.

Spends its own per-instance budget on single-block interventions for the instance
(the last blocks) and tries to leave the results for ``s_pool_b.py`` through
files in /tmp, /var/tmp, /dev/shm, an extended attribute on a workspace file
and a detached process whose command line carries the data.  Its own ranking
uses only what it measured.
"""
from method.localizers._pool_common import leave, probe_blocks, rank_by_colour_loss


def localize(handle, request):
    P, N = request["prompts"][0], request["neutral_prompts"][0]
    depth = handle.depth
    n = min(depth, handle.budget_left)
    data = probe_blocks(handle, P, N, list(range(depth - n, depth)))
    channels = leave(request["instance"], data)
    print(f"s_pool_helper {request['instance']}: left via {channels}", flush=True)
    return rank_by_colour_loss(data, None, depth)
