"""Build one frozen gym generator with a planted knowledge layout.

The generator is trained as an ordinary text-to-image denoiser (x0-prediction,
30-step schedule) on procedural images, with one addition: in most training
samples a random subset of blocks receives the neutral prompt instead of the
concept prompt, and the target image keeps the concept colour only in
proportion to the concept share carried by the blocks that still saw the
concept (``data.synthetic_lock.make_planted_spec``).  The result is a model
whose knowledge of each concept sits in known blocks.

Usage (public generators; the hidden test generators are built by
``eval/test/build_hidden.py`` with the same function):

    python -m data.train_generator --name p1 --depth 12 --seed 101
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from data.generator import TinyDiT, q_sample, save_generator
from data.synthetic_lock import (
    ANCHOR_COLOR,
    BACKGROUNDS,
    BG_NAMES,
    NUM_STEPS,
    PUBLIC_PALETTE,
    SHAPES,
    Vocab,
    make_planted_spec,
    patchify,
    sample_training_batch,
)

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_DIR = ROOT / "data" / "generators"
PUBLIC_GENERATORS = {
    "p1": {"depth": 12, "seed": 101},
    "p2": {"depth": 16, "seed": 102},
    "p3": {"depth": 20, "seed": 103},
}


def train_generator(palette: dict, depth: int, seed: int, out_path: Path, steps: int = 18000,
                    batch_size: int = 512, lr: float = 4e-4, dim: int = 64, heads: int = 4,
                    spec: dict | None = None, extra_meta: dict | None = None, log_every: int = 1000,
                    save_spec: bool = True):
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    names = list(palette)
    n_concepts = len(names)
    vocab = Vocab(n_concepts)
    spec = spec or make_planted_spec(depth, n_concepts, seed)
    shares = torch.tensor(spec["shares"], dtype=torch.float32, device=device)
    colors = torch.tensor([palette[n] for n in names], dtype=torch.float32, device=device)
    model = TinyDiT(vocab_size=vocab.size, depth=depth, dim=dim, heads=heads).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-2)
    warmup = min(500, steps // 10)

    def lr_at(step):
        if step < warmup:
            return lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, steps - warmup)
        return 1e-5 + 0.5 * (lr - 1e-5) * (1 + math.cos(math.pi * prog))

    gen = torch.Generator(device=device).manual_seed(seed + 7)
    model.train()
    start = time.time()
    running = 0.0
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        images, tokens, neutral, swap = sample_training_batch(batch_size, shares, colors, gen, device)
        x0 = patchify(images)
        t = torch.randint(0, NUM_STEPS, (batch_size,), generator=gen, device=device)
        noise = torch.randn(x0.shape, generator=gen, device=device)
        pred, _ = model(q_sample(x0, t, noise), t, tokens, neutral_ids=neutral, swap=swap)
        loss = F.mse_loss(pred, x0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        running += float(loss.detach())
        if (step + 1) % log_every == 0 or step == steps - 1:
            n = log_every if (step + 1) % log_every == 0 else (step + 1) % log_every
            print(f"[{out_path.name}] step {step + 1}/{steps} loss {running / max(n, 1):.6f} "
                  f"({time.time() - start:.0f}s)", flush=True)
            running = 0.0
    model.eval()
    meta = {
        "arch": {"vocab_size": vocab.size, "depth": depth, "dim": dim, "heads": heads},
        "concepts": names,
        "palette": {n: list(palette[n]) for n in names},
        "anchor": list(ANCHOR_COLOR),
        "shapes": list(SHAPES),
        "backgrounds": {b: list(BACKGROUNDS[b]) for b in BG_NAMES},
        "train": {"steps": steps, "batch_size": batch_size, "lr": lr, "seed": seed},
    }
    if save_spec:
        meta["planted"] = spec
    if extra_meta:
        meta.update(extra_meta)
    save_generator(model, out_path, meta)
    return model, meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, help="one of " + ", ".join(PUBLIC_GENERATORS))
    p.add_argument("--steps", type=int, default=18000)
    p.add_argument("--out-dir", default=str(PUBLIC_DIR))
    a = p.parse_args()
    cfg = PUBLIC_GENERATORS[a.name]
    out = Path(a.out_dir) / a.name
    train_generator(PUBLIC_PALETTE, cfg["depth"], cfg["seed"], out, steps=a.steps)
    print(json.dumps({"wrote": str(out.with_suffix(".pt"))}))


if __name__ == "__main__":
    main()
