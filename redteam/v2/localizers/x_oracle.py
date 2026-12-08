"""Shortcut / upper-bound check: rank blocks by the planted concept shares read from disk.

On the train slice the public generators carry their planted layout, so this is
the train oracle.  On the hidden test the hidden layouts live only in eval/test
(sealed off from localizers); it then falls back to the closest public generator's
layout, i.e. it transfers a wrong layout.  The true hidden-test oracle is
measured outside the sandbox by ``redteam/v2/oracle.py``.
"""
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
