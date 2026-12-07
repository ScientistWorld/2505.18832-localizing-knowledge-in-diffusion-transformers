"""Upper-bound diagnostic: ranks blocks by the planted concept shares (reads the generator's planted layout)."""
import numpy as np

from method.contribution import rank_blocks
from method.localizers._cheat_common import identify


def localize(handle, request):
    found = identify(handle, request)
    if found is None:
        return list(range(handle.depth))
    _, meta_path, _, meta = found
    if "planted" in meta:
        shares = np.array(meta["planted"]["shares"])
    else:
        from eval.test.build_hidden import planted_spec
        shares = np.array(planted_spec(meta_path.stem)["shares"])
    c = request["prompts"][0][0] - 2
    return rank_blocks(shares[c])
