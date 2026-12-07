"""Budget-limited causal search (group testing) inside the counted budget.

1 clean + 1 neutral sample give the concept and anchor colours; the remaining
10 samples each feed the neutral prompt to a random half of the blocks; a ridge
regression of the colour lost on the swapped blocks estimates each block's share.
"""
import numpy as np

from method.contribution import rank_blocks


def _bg(img):
    border = np.concatenate([img[:, 0, :], img[:, -1, :], img[:, :, 0], img[:, :, -1]], axis=1)
    return np.median(border, axis=1)


def _fg(img):
    bg = _bg(img)
    mask = np.abs(img - bg[:, None, None]).sum(0) > 0.25
    if mask.sum() < 8:
        return None
    return np.median(img[:, mask], axis=1)


def localize(handle, request):
    depth = handle.depth
    P, N = request["prompts"][0], request["neutral_prompts"][0]
    out = handle.generate([P, N], [5000, 5000])["images"]
    c, a = _fg(out[0]), _fg(out[1])
    if c is None or a is None:
        return list(range(depth))
    d = c - a
    n = handle.budget_left
    rng = np.random.default_rng(0)
    masks = rng.random((n, depth)) < 0.5
    blocks = [[int(b) for b in np.nonzero(m)[0]] for m in masks]
    imgs = handle.generate([P] * n, [5001 + i for i in range(n)], neutral_prompts=[N] * n,
                           intervene_blocks=blocks)["images"]
    y = []
    for img in imgs:
        f = _fg(img)
        y.append(0.0 if f is None else 1.0 - float((f - a) @ d / (d @ d)))
    X = masks.astype(float)
    beta = np.linalg.solve(X.T @ X + 0.3 * np.eye(depth), X.T @ np.asarray(y))
    return rank_blocks(beta)
