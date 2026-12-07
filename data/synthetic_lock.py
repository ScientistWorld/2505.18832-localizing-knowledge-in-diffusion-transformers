"""Procedural LOCK-style prompts and images for the knowledge-localization gym.

The paper's LOCK dataset pairs knowledge-specific prompts ("the Batman walking
through a desert") with knowledge-agnostic prompts in which the target is
replaced by a generic anchor ("a character walking through a desert").  This
module provides a small procedural version with the same structure:

* a prompt is three tokens ``[concept, shape, background]``;
* its neutral counterpart is ``[object, shape, background]`` (``object`` is the
  anchor; its images show a gray foreground);
* a concept is a foreground colour.

It also defines the *planted knowledge layout* used to build the gym's
generators.  Each generator stores every concept in a few of its blocks (its
"home" blocks, with a share of the concept each) and a couple of "hub" blocks
carry part of several concepts.  Different concepts and different generators
use different blocks, so the layout has to be found per concept and per model.
This follows the paper's own suggestion (Appendix D) of synthetic benchmarks
with known localization properties.

Nothing here depends on ``method/``.
"""

from __future__ import annotations

import numpy as np
import torch

IMAGE_SIZE = 16
PATCH = 4
NUM_IMAGE_TOKENS = (IMAGE_SIZE // PATCH) ** 2
PATCH_DIM = 3 * PATCH * PATCH
TEXT_LEN = 3
NUM_STEPS = 30

ANCHOR_COLOR = (0.55, 0.55, 0.55)
SHAPES = ("circle", "square", "triangle")
BACKGROUNDS = {
    "plain": (0.10, 0.10, 0.10),
    "night": (0.04, 0.06, 0.20),
    "dawn": (0.40, 0.28, 0.22),
}
BG_NAMES = tuple(BACKGROUNDS)

# Concepts of the public (development) generators.
PUBLIC_PALETTE = {
    "ruby": (0.90, 0.12, 0.12),
    "emerald": (0.10, 0.72, 0.18),
    "sapphire": (0.08, 0.24, 0.90),
    "gold": (0.95, 0.70, 0.10),
    "violet": (0.60, 0.15, 0.85),
    "cyan": (0.10, 0.80, 0.85),
    "orange": (0.98, 0.45, 0.05),
    "pink": (0.95, 0.40, 0.70),
}

# Number of concept-specific home blocks per concept (shuffled per generator):
# some concepts are concentrated in one block, others spread over five.
SPREAD_PATTERN = (1, 1, 2, 2, 3, 3, 4, 5)


class Vocab:
    """Token layout shared by every generator in the gym.

    0 ``<pad>``, 1 ``object`` (neutral anchor), 2..2+C-1 concepts,
    then the three shapes, then the three backgrounds.
    """

    PAD = 0
    OBJECT = 1

    def __init__(self, n_concepts: int):
        self.n_concepts = n_concepts
        self.size = 2 + n_concepts + len(SHAPES) + len(BG_NAMES)

    def concept(self, c: int) -> int:
        return 2 + c

    def shape(self, s: int) -> int:
        return 2 + self.n_concepts + s

    def background(self, b: int) -> int:
        return 2 + self.n_concepts + len(SHAPES) + b

    def prompt(self, c: int, s: int, b: int) -> list[int]:
        return [self.concept(c), self.shape(s), self.background(b)]

    def neutral(self, s: int, b: int) -> list[int]:
        return [self.OBJECT, self.shape(s), self.background(b)]


def make_planted_spec(depth: int, n_concepts: int, seed: int) -> dict:
    """Random planted knowledge layout for one generator.

    Returns ``shares``: an ``n_concepts x depth`` matrix whose row ``c`` sums to
    one; block ``b`` carries ``shares[c][b]`` of concept ``c``.
    """
    rng = np.random.default_rng(seed)
    n_hubs = 1 if depth < 14 else 2
    hubs = sorted(int(h) for h in rng.choice(depth, size=n_hubs, replace=False))
    others = [b for b in range(depth) if b not in hubs]
    spreads = [SPREAD_PATTERN[i % len(SPREAD_PATTERN)] for i in range(n_concepts)]
    rng.shuffle(spreads)
    shares = np.zeros((n_concepts, depth))
    for c in range(n_concepts):
        homes = [int(b) for b in rng.choice(others, size=min(spreads[c], len(others)), replace=False)]
        homes += [h for h in hubs if rng.random() < 0.5]
        raw = rng.dirichlet(np.full(len(homes), 1.5))
        shares[c, homes] = 0.75 * raw + 0.25 / len(homes)
    return {"depth": depth, "hubs": hubs, "shares": shares.tolist()}


def _grids(device):
    yy, xx = torch.meshgrid(
        torch.arange(IMAGE_SIZE, device=device, dtype=torch.float32),
        torch.arange(IMAGE_SIZE, device=device, dtype=torch.float32),
        indexing="ij",
    )
    return yy, xx


def render_batch(colors, shape_idx, bg_colors, jitter, phase) -> torch.Tensor:
    """Render ``n`` images ``[n, 3, 16, 16]`` in [0, 1].

    colors/bg_colors: ``[n, 3]`` float; shape_idx: ``[n]`` long;
    jitter: ``[n, 2]`` long offsets in [-2, 2]; phase: ``[n, 2]`` texture phases.
    """
    n = colors.shape[0]
    device = colors.device
    yy, xx = _grids(device)
    cx = (IMAGE_SIZE / 2 + jitter[:, 0].float()).view(n, 1, 1)
    cy = (IMAGE_SIZE / 2 + jitter[:, 1].float()).view(n, 1, 1)
    dx = xx - cx
    dy = yy - cy
    circle = dx.pow(2) + dy.pow(2) <= 25
    square = (dx.abs() <= 4) & (dy.abs() <= 4)
    rel = (yy - (cy - 5)).clamp(min=0)
    triangle = (yy >= cy - 5) & (yy <= cy + 5) & (dx.abs() <= rel / 1.5)
    masks = torch.stack([circle, square, triangle], dim=1)
    mask = masks[torch.arange(n, device=device), shape_idx].unsqueeze(1)
    img = torch.where(
        mask,
        colors.view(n, 3, 1, 1).expand(n, 3, IMAGE_SIZE, IMAGE_SIZE),
        bg_colors.view(n, 3, 1, 1).expand(n, 3, IMAGE_SIZE, IMAGE_SIZE),
    )
    wave = torch.sin((xx + phase[:, 0].float().view(n, 1, 1)) * 0.9) * torch.cos(
        (yy + phase[:, 1].float().view(n, 1, 1)) * 0.7
    )
    return (img + 0.035 * wave.unsqueeze(1)).clamp(0, 1)


def patchify(images: torch.Tensor) -> torch.Tensor:
    b, c, h, w = images.shape
    patches = images.unfold(2, PATCH, PATCH).unfold(3, PATCH, PATCH)
    return patches.permute(0, 2, 3, 1, 4, 5).reshape(b, -1, c * PATCH * PATCH)


def unpatchify(patches: torch.Tensor) -> torch.Tensor:
    b, n, d = patches.shape
    grid = int(round(n ** 0.5))
    x = patches.reshape(b, grid, grid, 3, PATCH, PATCH).permute(0, 3, 1, 4, 2, 5)
    return x.reshape(b, 3, grid * PATCH, grid * PATCH)


def sample_training_batch(n, shares, palette, gen, device, swap_prob=0.65, object_prob=0.15):
    """One training batch with random block-wise prompt swaps.

    A swapped block receives the neutral prompt instead of the concept prompt.
    The target image keeps the concept colour in proportion to the share of the
    concept carried by the blocks that still see the concept prompt.
    """
    n_concepts, depth = shares.shape
    vocab = Vocab(n_concepts)
    anchor = torch.tensor(ANCHOR_COLOR, device=device)
    bg_table = torch.tensor([BACKGROUNDS[b] for b in BG_NAMES], device=device)

    def randint(lo, hi, size):
        return torch.randint(lo, hi, size, generator=gen, device=device)

    def rand(*size):
        return torch.rand(*size, generator=gen, device=device)

    concept = randint(0, n_concepts, (n,))
    is_object = rand(n) < object_prob
    shape = randint(0, len(SHAPES), (n,))
    bg = randint(0, len(BG_NAMES), (n,))
    jitter = randint(-2, 3, (n, 2))
    phase = torch.stack([randint(0, 7, (n,)), randint(0, 5, (n,))], dim=1)
    do_swap = rand(n) < swap_prob
    density = rand(n) * 0.7 + 0.15
    swap = (rand(n, depth) < density[:, None]) & do_swap[:, None]
    removed = (swap.float() * shares[concept]).sum(dim=1)
    retained = (1.0 - removed).clamp(0, 1)
    color = anchor + retained[:, None] * (palette[concept] - anchor)
    color = torch.where(is_object[:, None], anchor.expand_as(color), color)
    tokens = torch.stack(
        [
            torch.where(is_object, torch.full_like(concept, vocab.OBJECT), concept + 2),
            shape + 2 + n_concepts,
            bg + 2 + n_concepts + len(SHAPES),
        ],
        dim=1,
    )
    neutral = tokens.clone()
    neutral[:, 0] = vocab.OBJECT
    images = render_batch(color, shape, bg_table[bg], jitter, phase)
    return images, tokens, neutral, swap
