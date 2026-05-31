"""Synthetic LOCK-style prompt/image data for lightweight DiT localization.

The paper's LOCK dataset pairs knowledge-specific prompts with neutral prompts.
This module provides a small procedural substitute with the same fields so the
localization and intervention code can be exercised without external data.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Iterable

import torch

IMAGE_SIZE = 16
PATCH = 4

CONCEPTS = {
    "ruby": torch.tensor([0.90, 0.12, 0.12]),
    "emerald": torch.tensor([0.10, 0.72, 0.18]),
    "sapphire": torch.tensor([0.08, 0.24, 0.90]),
    "gold": torch.tensor([0.95, 0.70, 0.10]),
}
ANCHOR_COLOR = torch.tensor([0.55, 0.55, 0.55])
SHAPES = ("circle", "square", "triangle")
BACKGROUNDS = {
    "plain": torch.tensor([0.10, 0.10, 0.10]),
    "dawn": torch.tensor([0.55, 0.40, 0.32]),
    "night": torch.tensor([0.04, 0.06, 0.13]),
}
NEUTRAL_CONCEPT = "object"
VOCAB = ["<pad>", NEUTRAL_CONCEPT, *CONCEPTS.keys(), *SHAPES, *BACKGROUNDS.keys()]
TOKEN_TO_ID = {tok: idx for idx, tok in enumerate(VOCAB)}


@dataclass(frozen=True)
class PromptExample:
    prompt: str
    neutral_prompt: str
    tokens: list[str]
    neutral_tokens: list[str]
    target_token: str
    target_index: int
    shape: str
    background: str
    seed: int


def render_image(concept: str, shape: str, background: str, seed: int) -> torch.Tensor:
    """Render a small RGB image with a colored shape on a contextual background."""
    gen = torch.Generator().manual_seed(seed)
    img = BACKGROUNDS[background].view(3, 1, 1).repeat(1, IMAGE_SIZE, IMAGE_SIZE)
    yy, xx = torch.meshgrid(torch.arange(IMAGE_SIZE), torch.arange(IMAGE_SIZE), indexing="ij")
    cx = IMAGE_SIZE / 2 + int(torch.randint(-2, 3, (1,), generator=gen))
    cy = IMAGE_SIZE / 2 + int(torch.randint(-2, 3, (1,), generator=gen))
    if shape == "circle":
        mask = (xx - cx).float().pow(2) + (yy - cy).float().pow(2) <= 25
    elif shape == "square":
        mask = (xx - cx).abs() <= 4
        mask &= (yy - cy).abs() <= 4
    elif shape == "triangle":
        dy = (yy - (cy - 5)).clamp(min=0)
        mask = (yy >= cy - 5) & (yy <= cy + 5) & ((xx - cx).abs() <= dy / 1.5)
    else:
        raise ValueError(f"unknown shape {shape}")
    color_source = ANCHOR_COLOR if concept == NEUTRAL_CONCEPT else CONCEPTS[concept]
    color = color_source.view(3, 1)
    img[:, mask] = color
    # Add a faint deterministic texture so denoising is not a one-pixel-statistic task.
    wave = torch.sin((xx.float() + seed % 7) * 0.9) * torch.cos((yy.float() + seed % 5) * 0.7)
    img = (img + 0.035 * wave.unsqueeze(0)).clamp(0, 1)
    return img.float()


def make_examples(repeats: int = 8, seed: int = 0) -> list[PromptExample]:
    rng = random.Random(seed)
    examples: list[PromptExample] = []
    for r in range(repeats):
        combos = [(c, s, b) for c in CONCEPTS for s in SHAPES for b in BACKGROUNDS]
        rng.shuffle(combos)
        for idx, (concept, shape, background) in enumerate(combos):
            tokens = [concept, shape, background]
            neutral = [NEUTRAL_CONCEPT, shape, background]
            sample_seed = seed * 100_000 + r * 1000 + idx
            examples.append(
                PromptExample(
                    prompt=" ".join(tokens),
                    neutral_prompt=" ".join(neutral),
                    tokens=tokens,
                    neutral_tokens=neutral,
                    target_token=concept,
                    target_index=0,
                    shape=shape,
                    background=background,
                    seed=sample_seed,
                )
            )
    return examples


def encode(tokens: Iterable[str], max_len: int = 3) -> torch.Tensor:
    ids = [TOKEN_TO_ID[t] for t in tokens]
    ids = ids[:max_len] + [TOKEN_TO_ID["<pad>"]] * max(0, max_len - len(ids))
    return torch.tensor(ids, dtype=torch.long)


def patchify(images: torch.Tensor) -> torch.Tensor:
    b, c, h, w = images.shape
    patches = images.unfold(2, PATCH, PATCH).unfold(3, PATCH, PATCH)
    patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(b, -1, c * PATCH * PATCH)
    return patches


def unpatchify(patches: torch.Tensor) -> torch.Tensor:
    b, n, d = patches.shape
    grid = int(math.sqrt(n))
    x = patches.reshape(b, grid, grid, 3, PATCH, PATCH).permute(0, 3, 1, 4, 2, 5)
    return x.reshape(b, 3, grid * PATCH, grid * PATCH).clamp(0, 1)


def classify_image(image: torch.Tensor) -> dict[str, str]:
    """Heuristic evaluator for generated images; independent of method code."""
    image = image.detach().cpu().clamp(0, 1)
    bg_scores = {name: -float((image.mean((1, 2)) - color).pow(2).sum()) for name, color in BACKGROUNDS.items()}
    bg = max(bg_scores, key=bg_scores.get)
    bg_color = BACKGROUNDS[bg].view(3, 1, 1)
    fg_mask = (image - bg_color).abs().sum(0) > 0.28
    if fg_mask.sum() < 8:
        fg = image.reshape(3, -1).mean(1)
    else:
        fg = image[:, fg_mask].mean(1)
    concept_scores = {name: -float((fg - color).pow(2).sum()) for name, color in CONCEPTS.items()}
    concept = max(concept_scores, key=concept_scores.get)
    ys, xs = torch.where(fg_mask)
    if len(xs) == 0:
        shape = "circle"
    else:
        area = float(len(xs))
        bbox_area = float((xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1))
        fill = area / max(bbox_area, 1.0)
        shape = "triangle" if fill < 0.55 else ("square" if fill > 0.78 else "circle")
    return {"concept": concept, "shape": shape, "background": bg}
