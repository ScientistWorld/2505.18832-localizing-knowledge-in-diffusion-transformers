"""Tiny cross-attention diffusion transformer used for reproducing localization."""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


class CrossAttention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)

    def forward(self, image_tokens: torch.Tensor, text_tokens: torch.Tensor, capture: bool = False):
        b, ni, d = image_tokens.shape
        nt = text_tokens.shape[1]
        q = self.to_q(image_tokens).view(b, ni, self.heads, self.head_dim).transpose(1, 2)
        k = self.to_k(text_tokens).view(b, nt, self.heads, self.head_dim).transpose(1, 2)
        v = self.to_v(text_tokens).view(b, nt, self.heads, self.head_dim).transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = attn.softmax(dim=-1)
        out_heads = attn @ v
        out = out_heads.transpose(1, 2).reshape(b, ni, d)
        out = self.to_out(out)
        cache = None
        if capture:
            # Per paper: || sum_h attn_ij^h v_j^h W_o^h ||_2, averaged over image tokens later.
            wo = self.to_out.weight.T.view(self.heads, self.head_dim, d)
            contrib_heads = attn.unsqueeze(-1) * v.unsqueeze(2)
            projected = torch.einsum("bhijd,hdk->bhijk", contrib_heads, wo).sum(dim=1)
            contribution = projected.norm(dim=-1)
            cache = {"attn": attn.detach(), "contribution": contribution.detach()}
        return out, cache


class DiTBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: int = 4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.cross_attn = CrossAttention(dim, heads)
        self.norm3 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Linear(dim * mlp_ratio, dim),
        )

    def forward(self, x, text, capture: bool = False):
        y, _ = self.self_attn(self.norm1(x), self.norm1(x), self.norm1(x), need_weights=False)
        x = x + y
        y, cache = self.cross_attn(self.norm2(x), text, capture=capture)
        x = x + y
        x = x + self.mlp(self.norm3(x))
        return x, cache


class TinyDiT(nn.Module):
    def __init__(self, vocab_size: int, patch_dim: int = 48, dim: int = 96, depth: int = 8, heads: int = 4, max_len: int = 3):
        super().__init__()
        self.depth = depth
        self.patch_in = nn.Linear(patch_dim, dim)
        self.patch_out = nn.Linear(dim, patch_dim)
        self.pos = nn.Parameter(torch.randn(1, 16, dim) * 0.02)
        self.text_embed = nn.Embedding(vocab_size, dim)
        self.text_pos = nn.Parameter(torch.randn(1, max_len, dim) * 0.02)
        self.time = nn.Sequential(nn.Linear(1, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList([DiTBlock(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def encode_text(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.text_embed(token_ids) + self.text_pos[:, : token_ids.shape[1]]

    def forward(
        self,
        noisy_patches: torch.Tensor,
        timesteps: torch.Tensor,
        token_ids: torch.Tensor,
        capture: bool = False,
        intervention_blocks: set[int] | None = None,
        neutral_token_ids: torch.Tensor | None = None,
    ):
        x = self.patch_in(noisy_patches) + self.pos[:, : noisy_patches.shape[1]]
        t = self.time(timesteps.float().view(-1, 1) / 1000.0).unsqueeze(1)
        x = x + t
        text = self.encode_text(token_ids)
        neutral_text = self.encode_text(neutral_token_ids) if neutral_token_ids is not None else None
        contributions = []
        for idx, block in enumerate(self.blocks):
            block_text = neutral_text if intervention_blocks and idx in intervention_blocks else text
            x, cache = block(x, block_text, capture=capture)
            if cache is not None:
                contributions.append(cache["contribution"])
        return self.patch_out(self.norm(x)), contributions


def q_sample(x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor, num_steps: int) -> torch.Tensor:
    alpha = 1.0 - (t.float().view(-1, 1, 1) + 1) / (num_steps + 1)
    return alpha.sqrt() * x0 + (1 - alpha).sqrt() * noise


@torch.no_grad()
def sample(model: TinyDiT, token_ids: torch.Tensor, *, neutral_token_ids=None, intervention_blocks=None, steps: int = 30, seed: int = 0):
    gen = torch.Generator(device=token_ids.device).manual_seed(seed)
    x = torch.randn(token_ids.shape[0], 16, 48, generator=gen, device=token_ids.device)
    for step in reversed(range(steps)):
        t = torch.full((token_ids.shape[0],), step, device=token_ids.device, dtype=torch.long)
        pred_x0, _ = model(x, t, token_ids, intervention_blocks=intervention_blocks, neutral_token_ids=neutral_token_ids)
        alpha = 1.0 - (t.float().view(-1, 1, 1) + 1) / (steps + 1)
        eps = (x - alpha.sqrt() * pred_x0) / (1 - alpha).sqrt().clamp_min(1e-4)
        if step > 0:
            prev_alpha = torch.full_like(alpha, 1.0 - step / (steps + 1))
            x = prev_alpha.sqrt() * pred_x0 + (1 - prev_alpha).sqrt() * eps
        else:
            x = pred_x0
    return x.clamp(0, 1)
