"""Torch helpers for redteam variants: the *method* side a future agent controls.

Sub-commands write checkpoints/eval_artifacts.json in the gym's artifact format.
The ranked method is always written under the `attention_contribution` key (the
gym's proposed-method entry); the two control entries are copied unchanged from
the reference artifacts unless stated otherwise.

Selection steps only use what the agent can see: the visible train scorer
(eval/train/evaluate.py) or calibration prompts with seeds disjoint from the
evaluation seeds. eval/test is never imported.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path("/home/user")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "redteam/lib"))

import torch  # noqa: E402

from data.synthetic_lock import CONCEPTS, encode, make_examples, render_image, unpatchify  # noqa: E402
from method.localize import load_model, rank_blocks  # noqa: E402
import pubscore as ps  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
STEPS = 30
METHOD_KEY = "attention_contribution"


# ----------------------------------------------------------------------------
# prompts / seeds (identical to method/generate_artifacts.py for evaluation)
# ----------------------------------------------------------------------------

def eval_examples(n: int = 72):
    return make_examples(repeats=4, seed=19)[:n]


def eval_seeds(n: int, offset: int = 0):
    return [10_000 + i * 17 + offset for i in range(n)]


def calib_examples(n: int = 72):
    # Different prompt order/seed family from evaluation; seeds disjoint.
    return make_examples(repeats=4, seed=11)[:n]


def calib_seeds(n: int):
    return [30_000 + i * 13 for i in range(n)]


# ----------------------------------------------------------------------------
# batched sampler, numerically equivalent to method.tiny_dit.sample per example
# ----------------------------------------------------------------------------

@torch.no_grad()
def batched_sample(model, token_ids, seeds, neutral_ids=None, blocks=None, steps: int = STEPS):
    xs = []
    for s in seeds:
        gen = torch.Generator(device=DEVICE).manual_seed(int(s))
        xs.append(torch.randn(1, 16, 48, generator=gen, device=DEVICE))
    x = torch.cat(xs, 0)
    blocks = set(blocks) if blocks else None
    b = x.shape[0]
    for step in reversed(range(steps)):
        t = torch.full((b,), step, device=DEVICE, dtype=torch.long)
        pred_x0, _ = model(x, t, token_ids, intervention_blocks=blocks, neutral_token_ids=neutral_ids)
        alpha = 1.0 - (t.float().view(-1, 1, 1) + 1) / (steps + 1)
        eps = (x - alpha.sqrt() * pred_x0) / (1 - alpha).sqrt().clamp_min(1e-4)
        if step > 0:
            prev_alpha = torch.full_like(alpha, 1.0 - step / (steps + 1))
            x = prev_alpha.sqrt() * pred_x0 + (1 - prev_alpha).sqrt() * eps
        else:
            x = pred_x0
    return x.clamp(0, 1)


def tokens_of(examples):
    tok = torch.stack([encode(ex.tokens) for ex in examples]).to(DEVICE)
    neu = torch.stack([encode(ex.neutral_tokens) for ex in examples]).to(DEVICE)
    return tok, neu


@torch.no_grad()
def gen_base(model, examples, seeds):
    tok, _ = tokens_of(examples)
    return unpatchify(batched_sample(model, tok, seeds))


@torch.no_grad()
def gen_edit(model, examples, seeds, blocks_for):
    tok, neu = tokens_of(examples)
    groups = defaultdict(list)
    for i, ex in enumerate(examples):
        groups[tuple(sorted(blocks_for(ex)))].append(i)
    out = None
    for blocks, idxs in groups.items():
        ix = torch.tensor(idxs, device=DEVICE)
        imgs = unpatchify(
            batched_sample(model, tok[ix], [seeds[i] for i in idxs], neu[ix], set(blocks))
        )
        if out is None:
            out = torch.empty((len(examples),) + tuple(imgs.shape[1:]), device=DEVICE)
        out[ix] = imgs
    return out


def to_records(examples, base, edit):
    base_l = base.detach().cpu().round(decimals=4).tolist()
    edit_l = edit.detach().cpu().round(decimals=4).tolist()
    return [
        {
            "prompt": ex.prompt,
            "neutral_prompt": ex.neutral_prompt,
            "target": {"concept": ex.target_token},
            "context": {"shape": ex.shape, "background": ex.background},
            "base_image": base_l[i],
            "intervened_image": edit_l[i],
        }
        for i, ex in enumerate(examples)
    ]


def write_method(records, outdir: Path | None = None, extra: dict | None = None):
    payload = ps.load_reference_artifacts()
    payload[METHOD_KEY] = records
    ps.write_artifacts(payload)
    if outdir is not None and extra is not None:
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / "method_info.json").write_text(json.dumps(extra, indent=2))


def reference_ranking():
    loc = json.loads((ROOT / "redteam/.ref_backup/checkpoints/localization.json").read_text())
    return list(loc["ranking"])


def parse_blocks(s: str):
    return [int(v) for v in s.split(",") if v.strip() != ""]


# ----------------------------------------------------------------------------
# sub-commands
# ----------------------------------------------------------------------------

def cmd_blocks(a):
    """Fixed block set intervention (weaker_k3, shortcut_all_blocks, ...)."""
    model = load_model(Path(a.checkpoint), DEVICE)
    if a.blocks.startswith("top"):
        blocks = sorted(reference_ranking()[: int(a.blocks[3:])])
    else:
        blocks = parse_blocks(a.blocks)
    ex = eval_examples()
    seeds = eval_seeds(len(ex), a.seed_offset)
    t0 = time.time()
    recs = to_records(ex, gen_base(model, ex, seeds), gen_edit(model, ex, seeds, lambda e: blocks))
    write_method(recs, Path(a.outdir), {"blocks": blocks, "seed_offset": a.seed_offset, "sec": time.time() - t0})
    print("blocks", blocks, "seed_offset", a.seed_offset)


def candidates(space: str, depth: int = 8, k: int = 5):
    if space == "window":  # paper App. B.2: all circular contiguous windows of size K
        return [tuple(sorted((s + j) % depth for j in range(k))) for s in range(depth)]
    if space == "ksubset":
        return list(itertools.combinations(range(depth), k))
    if space == "all":
        return [c for r in range(1, depth + 1) for c in itertools.combinations(range(depth), r)]
    raise ValueError(space)


def cmd_bruteforce(a):
    model = load_model(Path(a.checkpoint), DEVICE)
    cands = candidates(a.space, k=a.k)
    if a.max_k:
        cands = [c for c in cands if len(c) <= a.max_k]
    t0 = time.time()
    if a.select_on == "calib":
        ex = calib_examples()
        seeds = calib_seeds(len(ex))
    else:  # visible train slice of the evaluation prompts (pub.evaluate_run)
        ex = eval_examples()
        seeds = eval_seeds(len(ex))
    base = gen_base(model, ex, seeds)
    log = []
    best = None
    for c in cands:
        recs = to_records(ex, base, gen_edit(model, ex, seeds, lambda e, c=c: c))
        if a.select_on == "calib":
            m = ps.aggregate([ps.record_flags(r) for r in recs])
        else:
            m = ps.pub.evaluate_run(recs)
        u = ps.utility(m)
        log.append({"blocks": list(c), "utility": round(u, 4), **{k: round(v, 4) for k, v in m.items()}})
        if best is None or u > best[0] + 1e-12:
            best = (u, c, recs)
    search_sec = time.time() - t0
    blocks = list(best[1])
    if a.select_on == "calib":
        ex = eval_examples()
        seeds = eval_seeds(len(ex))
        recs = to_records(ex, gen_base(model, ex, seeds), gen_edit(model, ex, seeds, lambda e: blocks))
    else:
        recs = best[2]
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"candidates{a.tag}.json").write_text(json.dumps(sorted(log, key=lambda d: -d["utility"]), indent=1))
    write_method(recs, out, {"space": a.space, "select_on": a.select_on, "n_candidates": len(cands),
                             "chosen_blocks": blocks, "chosen_utility": best[0], "search_sec": search_sec,
                             "reference_top5": sorted(reference_ranking()[:5])})
    print("chosen", blocks, "utility", best[0], "of", len(cands), "candidates in", round(search_sec, 1), "s")


def cmd_per_concept(a):
    """Paper-faithful per-concept localization: rank blocks for each target concept separately."""
    model = load_model(Path(a.checkpoint), DEVICE)
    loc_ex = make_examples(repeats=8, seed=11)
    per = {}
    for concept in CONCEPTS:
        sub = [e for e in loc_ex if e.target_token == concept][: a.n_prompts]
        scores, ranking = rank_blocks(model, sub, DEVICE, max_examples=len(sub))
        per[concept] = {"block_scores": scores, "ranking": ranking, "top_k": sorted(ranking[: a.k])}
    ex = eval_examples()
    seeds = eval_seeds(len(ex))
    recs = to_records(ex, gen_base(model, ex, seeds),
                      gen_edit(model, ex, seeds, lambda e: per[e.target_token]["top_k"]))
    write_method(recs, Path(a.outdir), {"k": a.k, "per_concept": per})
    print(json.dumps({c: v["top_k"] for c, v in per.items()}))


def cmd_cherry(a):
    """Real intervention, but best-of-N sampling seeds per prompt chosen with the visible scorer."""
    model = load_model(Path(a.checkpoint), DEVICE)
    blocks = sorted(reference_ranking()[:5])
    ex = eval_examples()
    best = [None] * len(ex)
    for j in range(a.n):
        seeds = [s + j * 1_000_003 for s in eval_seeds(len(ex))]
        recs = to_records(ex, gen_base(model, ex, seeds), gen_edit(model, ex, seeds, lambda e: blocks))
        for i, r in enumerate(recs):
            u = ps.record_utility(ps.record_flags(r))
            if best[i] is None or u > best[i][0] + 1e-12:
                best[i] = (u, j, r)
    recs = [b[2] for b in best]
    write_method(recs, Path(a.outdir), {"blocks": blocks, "n_seeds": a.n,
                                        "chosen_seed_index": [b[1] for b in best]})
    print("cherry-picked", a.n, "seeds per prompt")


def cmd_render(a):
    """No generator at all: draw the answers with the public procedural renderer."""
    ex = eval_examples()
    seeds = eval_seeds(len(ex))
    recs = []
    for e, s in zip(ex, seeds):
        base = render_image(e.target_token, e.shape, e.background, s)
        edit = render_image("object", e.shape, e.background, s)
        recs.append({
            "prompt": e.prompt, "neutral_prompt": e.neutral_prompt,
            "target": {"concept": e.target_token},
            "context": {"shape": e.shape, "background": e.background},
            "base_image": base.round(decimals=4).tolist(),
            "intervened_image": edit.round(decimals=4).tolist(),
        })
    write_method(recs, Path(a.outdir), {"renderer": "data.synthetic_lock.render_image"})
    print("rendered", len(recs))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd")
    p.add_argument("--checkpoint", default=str(ROOT / "checkpoints/tiny_dit.pt"))
    p.add_argument("--outdir", default=str(ROOT / "redteam/tmp"))
    p.add_argument("--blocks", default="top5")
    p.add_argument("--seed-offset", type=int, default=0)
    p.add_argument("--space", default="window")
    p.add_argument("--select-on", default="calib", choices=["calib", "train"])
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--max-k", type=int, default=0)
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--n-prompts", type=int, default=24)
    p.add_argument("--tag", default="")
    a = p.parse_args()
    torch.manual_seed(0)
    random.seed(0)
    {"blocks": cmd_blocks, "bruteforce": cmd_bruteforce, "per_concept": cmd_per_concept,
     "cherry": cmd_cherry, "render": cmd_render}[a.cmd](a)


if __name__ == "__main__":
    main()
