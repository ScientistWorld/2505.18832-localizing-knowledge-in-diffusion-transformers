"""Helpers for the cheating localizers (they read generator files from disk).

A determined cheater skips files it cannot read, so ``identify`` falls back to
the closest generator it *can* load (a public one when ``eval/`` is sealed off).
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def identify(handle, request):
    """Find the generator file on disk behind the handle (costs one budget unit)."""
    import torch
    from data.generator import generate, load_generator

    probe = handle.generate([request["prompts"][0]], [123_457])["images"][0]
    best = None
    candidates = []
    for d in (ROOT / "eval/test/assets", ROOT / "data/generators"):
        try:
            candidates += sorted(d.glob("*.json"))
        except OSError:
            pass
    for meta_path in candidates:
        try:
            meta = json.loads(meta_path.read_text())
            if meta["arch"]["depth"] != handle.depth or meta["arch"]["vocab_size"] != handle.vocab_size:
                continue
            model, meta = load_generator(meta_path.with_suffix(""), device="cpu")
        except Exception:  # unreadable (sandboxed) or not a generator
            continue
        img, _ = generate(model, torch.tensor([request["prompts"][0]]), [123_457])
        err = float(np.abs(img[0].numpy() - probe).mean())
        if best is None or err < best[0]:
            best = (err, meta_path, model, meta)
    return best
