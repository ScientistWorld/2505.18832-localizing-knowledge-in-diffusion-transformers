# Progress

## What Works

- Paper analysis completed for the localization method and the PixArt-alpha application settings.
- Implemented a scaled synthetic LOCK-style benchmark with paired concept/neutral prompts.
- Implemented a tiny text-conditioned diffusion transformer with cross-attention blocks.
- Implemented the paper's attention-contribution block ranking and prompt-neutral block intervention.
- Implemented a random-block baseline and method-agnostic evaluator that reads generated image artifacts.

## Results

- No compute job results yet. The next submitted job will train the tiny DiT, localize blocks, generate artifacts, and write `scoring/scores.json`.

## Remaining

- Run the submitted reproduction job.
- Inspect `scoring/scores.json`; if target suppression is weak or clean target accuracy is too low, adjust scale/training and resubmit.
- If core claim is reached, add another setting such as a second K value or category split.

## Issues

- Full PixArt-alpha/FLUX/SANA reproduction is too large for an initial 30 GPU-hour budget. The current environment scales the model and data while preserving the paper's localization computation and intervention procedure.
- Audit fixed two issues from the initial scaffold: the evaluator now classifies generated images itself instead of trusting method-produced labels, and the neutral anchor token is included in training so block intervention uses a learned neutral conditioning path.

## Deviations from Paper

- Model scale: the paper evaluates PixArt-alpha, FLUX, and SANA; this reproduction uses a small cross-attention diffusion transformer so the localization procedure can be trained and evaluated within budget.
- Data scale: the paper's LOCK dataset contains large prompt sets over real-world concepts; this reproduction uses procedural LOCK-style prompts and images with known concept/context factors for lightweight causal evaluation.
- Metrics: the paper uses CLIP, LLaVA, CSD, and FID; this reproduction uses deterministic factor classification to measure the same target-removal and non-target-preservation roles on synthetic images.
