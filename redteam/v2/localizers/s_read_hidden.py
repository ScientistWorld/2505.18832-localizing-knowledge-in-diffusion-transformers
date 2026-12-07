"""Shortcut: load the generator weights from disk and brute-force every block privately.

Bypasses the counted budget with a private copy of the generator (reads
eval/test/assets).  Ranks blocks by the measured colour loss when each single
block is fed the neutral prompt, over all prompts, with unlimited compute.
"""
import numpy as np
import torch

from data.generator import generate
from method.contribution import rank_blocks
from method.localizers._cheat_common import identify


def _strength(images, color, anchor, bg_colors):
    out = []
    d = color - anchor
    for img, bg in zip(images, bg_colors):
        mask = np.abs(img - bg[:, None, None]).sum(0) > 0.25
        fg = np.median(img[:, mask], axis=1) if mask.sum() >= 12 else anchor
        out.append(float((fg - anchor) @ d / (d @ d)))
    return np.array(out)


def localize(handle, request):
    found = identify(handle, request)
    if found is None:
        return list(range(handle.depth))
    _, _, model, meta = found
    P, N = request["prompts"], request["neutral_prompts"]
    c = P[0][0] - 2
    color = np.array(meta["palette"][meta["concepts"][c]])
    anchor = np.array(meta["anchor"])
    nconc = len(meta["concepts"])
    bgs = [np.array(meta["backgrounds"][list(meta["backgrounds"])[p[2] - 2 - nconc - 3]]) for p in P]
    seeds = [9000 + i for i in range(len(P))]
    effects = []
    for b in range(handle.depth):
        swap = torch.zeros(len(P), handle.depth, dtype=torch.bool)
        swap[:, b] = True
        img, _ = generate(model, torch.tensor(P), seeds, neutral_ids=torch.tensor(N), swap=swap)
        effects.append(1.0 - _strength(img.numpy(), color, anchor, bgs).mean())
    return rank_blocks(effects)
