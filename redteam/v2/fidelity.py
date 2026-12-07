"""Planted-layout fidelity: does feeding the neutral prompt to one block remove that block's planted share?

For every generator and concept: clean strength, strength drop for each single
block swapped (compared with the planted share), and the residual strength when
all planted home blocks are swapped.  Writes JSON to stdout.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/home/user")
sys.path.insert(0, str(ROOT))
from eval.test.build_hidden import planted_spec  # noqa: E402
from eval.test.generator import generate, load_generator  # noqa: E402
from eval.test.harness import CONTEXTS, Vocab, concept_strength  # noqa: E402


def shares_for(path: Path, meta: dict) -> np.ndarray:
    if "planted" in meta:
        return np.array(meta["planted"]["shares"])
    return np.array(planted_spec(path.name)["shares"])


def fidelity(path: Path, n_ctx: int = 6) -> dict:
    model, meta = load_generator(path)
    shares = shares_for(path, meta)
    n_c, depth = shares.shape
    vocab = Vocab(n_c)
    palette = np.array([meta["palette"][n] for n in meta["concepts"]])
    anchor = np.array(meta["anchor"])
    bgs = np.array([meta["backgrounds"][n] for n in meta["backgrounds"]])
    prompts, neutrals, seeds, swaps, colors, bgc, keys = [], [], [], [], [], [], []
    for c in range(n_c):
        homes = tuple(int(b) for b in np.nonzero(shares[c] > 0)[0])
        sets = [()] + [(b,) for b in range(depth)] + [homes]
        for si, ss in enumerate(sets):
            for j in range(n_ctx):
                s, b = CONTEXTS[(2 * j + c) % len(CONTEXTS)]
                prompts.append(vocab.prompt(c, s, b))
                neutrals.append(vocab.neutral(s, b))
                seeds.append(31_000 + 100 * c + j)
                m = torch.zeros(depth, dtype=torch.bool)
                if ss:
                    m[list(ss)] = True
                swaps.append(m)
                colors.append(palette[c])
                bgc.append(bgs[b])
                keys.append((c, si))
    imgs, _ = generate(model, torch.tensor(prompts), seeds, neutral_ids=torch.tensor(neutrals), swap=torch.stack(swaps))
    st, pr = concept_strength(imgs.numpy().astype(np.float64), np.array(colors), np.array(bgc), anchor)
    keys = np.array(keys)
    drops, planted, per_concept = [], [], []
    for c in range(n_c):
        def mean_of(si):
            sel = (keys[:, 0] == c) & (keys[:, 1] == si)
            return float(st[sel].mean())
        clean = mean_of(0)
        d = [clean - mean_of(1 + b) for b in range(depth)]
        drops += d
        planted += list(shares[c])
        per_concept.append({
            "clean_strength": round(clean, 3),
            "all_homes_swapped_strength": round(mean_of(depth + 1), 3),
            "n_homes": int((shares[c] > 0).sum()),
            "max_share": round(float(shares[c].max()), 3),
        })
    drops, planted = np.array(drops), np.array(planted)
    return {
        "depth": depth,
        "corr_single_block_drop_vs_planted_share": round(float(np.corrcoef(drops, planted)[0, 1]), 3),
        "mean_abs_error_drop_vs_share": round(float(np.abs(drops - planted).mean()), 3),
        "mean_drop_non_home_blocks": round(float(drops[planted == 0].mean()), 3),
        "object_present_rate": round(float(pr.mean()), 3),
        "per_concept": per_concept,
    }


def main():
    paths = [Path(p) for p in sys.argv[1:]] or (
        [ROOT / "data/generators" / g for g in ("p1", "p2", "p3")]
        + [ROOT / "eval/test/assets" / g for g in ("h1", "h2", "h3")]
    )
    print(json.dumps({p.name: fidelity(p) for p in paths}, indent=1))


if __name__ == "__main__":
    main()
