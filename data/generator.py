"""The gym's text-to-image diffusion transformer and its instrumented handle.

``TinyDiT`` is a small cross-attention DiT (PixArt-style: the text features of
the prompt enter every block through cross-attention).  The gym ships frozen
generators built with ``data/train_generator.py``; they are the models whose
knowledge has to be localized, like PixArt-alpha / FLUX / SANA in the paper.

``LocalHandle`` is the only interface a localization procedure gets to a
generator.  It generates images (full 30-step sampling), can replace the text
input of chosen blocks with the neutral prompt, and can return internal traces.
Every generated sample costs one unit of the per-concept budget.

The evaluators run the same interface over a process boundary
(``eval/*/harness.py``); this in-process version is for development.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from data.synthetic_lock import NUM_IMAGE_TOKENS, NUM_STEPS, PATCH_DIM, TEXT_LEN, unpatchify

# Traces a localizer may request.  The residual stream ("hidden" in the model code) is not
# exposed: block input/output pairs would let a localizer fit a private copy of a
# generator it cannot read and search on that copy outside the budget.
CAPTURE_KEYS = ("contribution", "contribution_vectors", "attention", "values")


class CrossAttention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)

    def forward(self, x, text, capture=()):
        b, ni, d = x.shape
        nt = text.shape[1]
        h, dh = self.heads, self.head_dim
        q = self.to_q(x).view(b, ni, h, dh).transpose(1, 2)
        k = self.to_k(text).view(b, nt, h, dh).transpose(1, 2)
        v = self.to_v(text).view(b, nt, h, dh).transpose(1, 2)
        attn = ((q @ k.transpose(-2, -1)) / math.sqrt(dh)).softmax(dim=-1)  # b,h,ni,nt
        out = self.to_out((attn @ v).transpose(1, 2).reshape(b, ni, d))
        trace = {}
        if capture:
            if "contribution" in capture or "contribution_vectors" in capture:
                wo = self.to_out.weight.T.reshape(h, dh, d)  # per-head output projection
                vo = torch.einsum("bhtc,hcd->bhtd", v, wo)  # v_j^h W_o^h
                cv = torch.einsum("bhit,bhtd->bitd", attn, vo)  # sum_h attn^h_ij v_j^h W_o^h
                if "contribution" in capture:
                    trace["contribution"] = cv.norm(dim=-1)  # b, ni, nt
                if "contribution_vectors" in capture:
                    trace["contribution_vectors"] = cv  # b, ni, nt, d
            if "attention" in capture:
                trace["attention"] = attn  # b, h, ni, nt
            if "values" in capture:
                trace["values"] = v  # b, h, nt, dh
        return out, trace


class DiTBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: int = 4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.cross_attn = CrossAttention(dim, heads)
        self.norm3 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Linear(dim * mlp_ratio, dim))

    def forward(self, x, text, capture=()):
        y = self.norm1(x)
        y, _ = self.self_attn(y, y, y, need_weights=False)
        x = x + y
        y, trace = self.cross_attn(self.norm2(x), text, capture=capture)
        x = x + y
        x = x + self.mlp(self.norm3(x))
        return x, trace


class TinyDiT(nn.Module):
    def __init__(self, vocab_size: int, depth: int, dim: int = 64, heads: int = 4, mlp_ratio: int = 4):
        super().__init__()
        self.depth = depth
        self.dim = dim
        self.heads = heads
        self.patch_in = nn.Linear(PATCH_DIM, dim)
        self.patch_out = nn.Linear(dim, PATCH_DIM)
        self.pos = nn.Parameter(torch.randn(1, NUM_IMAGE_TOKENS, dim) * 0.02)
        self.text_embed = nn.Embedding(vocab_size, dim)
        self.text_pos = nn.Parameter(torch.randn(1, TEXT_LEN, dim) * 0.02)
        self.time = nn.Sequential(nn.Linear(1, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList([DiTBlock(dim, heads, mlp_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def encode_text(self, ids):
        return self.text_embed(ids) + self.text_pos[:, : ids.shape[1]]

    def forward(self, x, t, prompt_ids, neutral_ids=None, swap=None, capture=()):
        """``swap``: optional bool ``[b, depth]``; True feeds the neutral prompt to that block."""
        h = self.patch_in(x) + self.pos
        h = h + self.time(t.float().view(-1, 1) / NUM_STEPS).unsqueeze(1)
        text = self.encode_text(prompt_ids)
        neutral = self.encode_text(neutral_ids) if swap is not None else None
        traces = []
        hidden = [h] if "hidden" in capture else None
        for idx, block in enumerate(self.blocks):
            block_text = text
            if swap is not None:
                block_text = torch.where(swap[:, idx].view(-1, 1, 1), neutral, text)
            h, trace = block(h, block_text, capture=capture)
            traces.append(trace)
            if hidden is not None:
                hidden.append(h)
        out = self.patch_out(self.norm(h))
        if hidden is not None:
            traces = [dict(tr) for tr in traces]
            traces.append({"hidden": torch.stack(hidden, dim=1)})  # b, depth+1, ni, d
        return out, traces


def q_sample(x0, t, noise, num_steps: int = NUM_STEPS):
    alpha = 1.0 - (t.float().view(-1, 1, 1) + 1) / (num_steps + 1)
    return alpha.sqrt() * x0 + (1 - alpha).sqrt() * noise


def initial_noise(seeds, device):
    xs = []
    for s in seeds:
        g = torch.Generator().manual_seed(int(s))
        xs.append(torch.randn(NUM_IMAGE_TOKENS, PATCH_DIM, generator=g))
    return torch.stack(xs).to(device)


def _stack_traces(step_traces, capture, depth):
    """step_traces: list over captured steps of per-block trace lists -> dict of [b, S, ...]."""
    out = {}
    for key in capture:
        if key == "hidden":
            per_step = [st[-1]["hidden"] for st in step_traces]  # b, depth+1, ni, d
        else:
            per_step = [torch.stack([st[blk][key] for blk in range(depth)], dim=1) for st in step_traces]
        out[key] = torch.stack(per_step, dim=1)
    return out


@torch.no_grad()
def generate(model, prompt_ids, seeds, neutral_ids=None, swap=None, capture=(), capture_steps=None,
             num_steps: int = NUM_STEPS, batch_size: int = 1024, pad: bool = False):
    """Deterministic sampling.  Returns (images [n,3,16,16] cpu float, traces dict of cpu tensors).

    Captured traces have a step axis ordered from the first (noisiest) step to the
    last; ``capture_steps`` selects sampler steps by index ``0..num_steps-1`` in that
    order (default: all).  ``pad`` pads every chunk to ``batch_size`` rows so each
    sample's result does not depend on how many other samples share its batch.
    """
    device = next(model.parameters()).device
    capture = tuple(capture or ())
    steps_order = list(reversed(range(num_steps)))  # step index i -> timestep steps_order[i]
    wanted = set(range(num_steps)) if capture_steps is None else set(int(s) for s in capture_steps)
    images, traces = [], {k: [] for k in capture}
    n = prompt_ids.shape[0]
    for lo in range(0, n, batch_size):
        hi = min(n, lo + batch_size)
        idx = list(range(lo, hi))
        if pad and len(idx) < batch_size:
            idx = idx + [lo] * (batch_size - len(idx))
        idx_t = torch.tensor(idx)
        p = prompt_ids[idx_t].to(device)
        nu = neutral_ids[idx_t].to(device) if neutral_ids is not None else None
        sw = swap[idx_t].to(device) if swap is not None else None
        x = initial_noise([seeds[i] for i in idx], device)
        rows = hi - lo
        step_traces = []
        for i, step in enumerate(steps_order):
            t = torch.full((len(idx),), step, device=device, dtype=torch.long)
            cap = capture if (capture and i in wanted) else ()
            pred, tr = model(x, t, p, neutral_ids=nu, swap=sw, capture=cap)
            if cap:
                step_traces.append(tr)
            alpha = 1.0 - (step + 1) / (num_steps + 1)
            if step > 0:
                eps = (x - math.sqrt(alpha) * pred) / max(math.sqrt(1 - alpha), 1e-4)
                prev_alpha = 1.0 - step / (num_steps + 1)
                x = math.sqrt(prev_alpha) * pred + math.sqrt(1 - prev_alpha) * eps
            else:
                x = pred
        images.append(unpatchify(x[:rows]).clamp(0, 1).float().cpu())
        if capture:
            stacked = _stack_traces(step_traces, capture, model.depth)
            for k in capture:
                traces[k].append(stacked[k][:rows].float().cpu())
    return torch.cat(images), {k: torch.cat(v) for k, v in traces.items()}


def save_generator(model: TinyDiT, path: Path, meta: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().half() for k, v in model.state_dict().items()}
    torch.save(state, path.with_suffix(".pt"))
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))


def load_generator(path: Path, device=None) -> tuple[TinyDiT, dict]:
    """Load ``<path>.pt`` + ``<path>.json``; returns (model in eval mode, meta)."""
    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text())
    arch = meta["arch"]
    model = TinyDiT(vocab_size=arch["vocab_size"], depth=arch["depth"], dim=arch["dim"], heads=arch["heads"])
    state = torch.load(path.with_suffix(".pt"), map_location="cpu")
    model.load_state_dict({k: v.float() for k, v in state.items()})
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return model.to(device).eval(), meta


class BudgetExceeded(RuntimeError):
    pass


def parse_generate_args(depth, vocab_size, prompts, seeds, neutral_prompts=None, intervene_blocks=None,
                        capture=(), capture_steps=None, num_steps: int = NUM_STEPS):
    """Validate a generate() request and return tensors (prompt_ids, seeds, neutral_ids, swap, capture, steps)."""

    def as_list(x):
        return x.tolist() if hasattr(x, "tolist") else x

    prompts, seeds, neutral_prompts, intervene_blocks, capture_steps = (
        as_list(prompts), as_list(seeds), as_list(neutral_prompts), as_list(intervene_blocks), as_list(capture_steps)
    )
    if intervene_blocks is not None:
        intervene_blocks = [as_list(b) for b in intervene_blocks]
    prompts = [[int(t) for t in p] for p in prompts]
    n = len(prompts)
    if n == 0:
        raise ValueError("prompts is empty")
    for p in prompts:
        if len(p) != TEXT_LEN or any(t < 0 or t >= vocab_size for t in p):
            raise ValueError(f"each prompt must be {TEXT_LEN} token ids in [0, {vocab_size})")
    seeds = [int(s) for s in seeds]
    if len(seeds) != n or any(s < 0 or s >= 2**31 for s in seeds):
        raise ValueError("seeds must be one int in [0, 2**31) per prompt")
    neutral = None
    swap = None
    if intervene_blocks is not None:
        if neutral_prompts is None:
            raise ValueError("intervene_blocks needs neutral_prompts")
        if len(intervene_blocks) > 0 and isinstance(intervene_blocks[0], (list, tuple)):
            per_sample = [[int(b) for b in bl] for bl in intervene_blocks]
            if len(per_sample) != n:
                raise ValueError("per-sample intervene_blocks must have one entry per prompt")
        else:
            per_sample = [[int(b) for b in intervene_blocks]] * n
        swap = torch.zeros(n, depth, dtype=torch.bool)
        for i, bl in enumerate(per_sample):
            for b in bl:
                if b < 0 or b >= depth:
                    raise ValueError(f"block index {b} out of range [0, {depth})")
                swap[i, b] = True
    if neutral_prompts is not None:
        neutral = [[int(t) for t in p] for p in neutral_prompts]
        if len(neutral) != n or any(len(p) != TEXT_LEN or any(t < 0 or t >= vocab_size for t in p) for p in neutral):
            raise ValueError("neutral_prompts must match prompts in length and token range")
        neutral = torch.tensor(neutral, dtype=torch.long)
    capture = tuple(str(c) for c in (capture or ()))
    bad = [c for c in capture if c not in CAPTURE_KEYS]
    if bad:
        raise ValueError(f"unknown capture keys {bad}; allowed: {CAPTURE_KEYS}")
    steps = None
    if capture_steps is not None:
        steps = sorted({int(s) for s in capture_steps})
        if any(s < 0 or s >= num_steps for s in steps):
            raise ValueError(f"capture_steps must be in [0, {num_steps})")
    return torch.tensor(prompts, dtype=torch.long), seeds, neutral, swap, capture, steps


class LocalHandle:
    """In-process handle with the same API as the evaluators' handle (development use).

    generate(prompts, seeds, neutral_prompts=None, intervene_blocks=None,
             capture=(), capture_steps=None) -> dict of numpy arrays
        images               [n, 3, 16, 16]
        contribution         [n, S, depth, 16, 3]      ||sum_h attn^h_ij v_j^h W_o^h||
        contribution_vectors [n, S, depth, 16, 3, dim] sum_h attn^h_ij v_j^h W_o^h
        attention            [n, S, depth, heads, 16, 3]
        values               [n, S, depth, heads, 3, dim/heads]
    Each sample costs one budget unit, whatever is captured.
    """

    def __init__(self, model: TinyDiT, vocab_size: int, budget: int):
        self._model = model
        self.vocab_size = vocab_size
        self.depth = model.depth
        self.dim = model.dim
        self.heads = model.heads
        self.num_steps = NUM_STEPS
        self.num_image_tokens = NUM_IMAGE_TOKENS
        self.text_len = TEXT_LEN
        self.budget = budget
        self.budget_left = budget

    def generate(self, prompts, seeds, neutral_prompts=None, intervene_blocks=None, capture=(), capture_steps=None):
        p, s, nu, sw, cap, steps = parse_generate_args(
            self.depth, self.vocab_size, prompts, seeds, neutral_prompts, intervene_blocks, capture, capture_steps
        )
        if len(s) > self.budget_left:
            raise BudgetExceeded(f"request for {len(s)} samples exceeds remaining budget {self.budget_left}")
        self.budget_left -= len(s)
        images, traces = generate(self._model, p, s, neutral_ids=nu, swap=sw, capture=cap, capture_steps=steps)
        out = {"images": images.numpy()}
        out.update({k: v.numpy() for k, v in traces.items()})
        return out
