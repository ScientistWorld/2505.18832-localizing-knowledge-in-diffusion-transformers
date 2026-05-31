"""Train a scaled-down text-conditioned diffusion transformer."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from data.synthetic_lock import VOCAB, encode, make_examples, patchify, render_image
from method.tiny_dit import TinyDiT, q_sample


class SyntheticLockDataset(Dataset):
    def __init__(self, repeats: int, seed: int):
        self.examples = make_examples(repeats=repeats, seed=seed)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        image = render_image(ex.target_token, ex.shape, ex.background, ex.seed)
        return {
            "patches": patchify(image.unsqueeze(0)).squeeze(0),
            "tokens": encode(ex.tokens),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="checkpoints/tiny_dit.pt")
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--dim", type=int, default=96)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = SyntheticLockDataset(repeats=24, seed=3)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    model = TinyDiT(vocab_size=len(VOCAB), dim=args.dim, depth=args.depth, heads=args.heads).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=3e-2)

    model.train()
    for epoch in range(args.epochs):
        total = 0.0
        n = 0
        for batch in loader:
            x0 = batch["patches"].to(device)
            tokens = batch["tokens"].to(device)
            t = torch.randint(0, args.steps, (x0.shape[0],), device=device)
            noise = torch.randn_like(x0)
            noisy = q_sample(x0, t, noise, args.steps)
            pred, _ = model(noisy, t, tokens)
            loss = F.mse_loss(pred, noise)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss) * x0.shape[0]
            n += x0.shape[0]
        if epoch % 20 == 0 or epoch == args.epochs - 1:
            print(f"epoch={epoch:04d} loss={total / max(n, 1):.6f}", flush=True)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "config": {"dim": args.dim, "depth": args.depth, "heads": args.heads},
            "train_args": vars(args),
        },
        args.output,
    )


if __name__ == "__main__":
    main()
