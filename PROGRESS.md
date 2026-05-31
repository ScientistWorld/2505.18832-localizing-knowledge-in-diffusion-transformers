# Progress

## What Works

- Paper analysis completed for the localization method and the PixArt-alpha application settings.
- Implemented a scaled synthetic LOCK-style benchmark with paired concept/neutral prompts.
- Implemented a tiny text-conditioned diffusion transformer with cross-attention blocks.
- Implemented the paper's attention-contribution block ranking and prompt-neutral block intervention.
- Implemented a random-block baseline and method-agnostic evaluator that reads generated image artifacts.

## Results

- Job `9a0c96b1-de0` trained for 160 epochs successfully and wrote `checkpoints/tiny_dit.pt`, `checkpoints/localization.json`, and `checkpoints/random_blocks.json`, but failed before evaluation due to a sampling bug.
- Job `f5301a9a-0ad` completed end-to-end and wrote `scoring/scores.json`.
- With K=3 localized blocks, clean target accuracy was 0.931 for both methods. Target suppression was weak: random blocks 0.014 and attention-contribution blocks 0.056. Context preservation was 0.597 for random blocks and 0.569 for attention-contribution blocks.
- This reaches `method_runs` because the actual attention-contribution localization and intervention algorithm executes through evaluation, but it is not `core_claim` because the localized intervention does not yet remove target knowledge while preserving context.

## Remaining

- Run the submitted K=5 reproduction job with the existing checkpoint.
- Compare attention-contribution blocks against both random blocks and least-contribution blocks; if target suppression remains weak, adjust the scaled training setup rather than claiming the core result.
- If core claim is reached, add another setting such as a second K value or category split.

## Issues

- Full PixArt-alpha/FLUX/SANA reproduction is too large for an initial 30 GPU-hour budget. The current environment scales the model and data while preserving the paper's localization computation and intervention procedure.
- Audit fixed two issues from the initial scaffold: the evaluator now classifies generated images itself instead of trusting method-produced labels, and the neutral anchor token is included in training so block intervention uses a learned neutral conditioning path.
- Fixed the `prev_alpha.sqrt()` crash in sampling from job `9a0c96b1-de0`; the next job reuses the completed checkpoint and resumes at localization/artifact generation.
- Job `f5301a9a-0ad` showed the first evaluated K=3 intervention is too weak. The next job increases K to 5 and adds a bottom-ranked block control to test whether the contribution ranking itself is meaningful at this scale.

## Deviations from Paper

- Model scale: the paper evaluates PixArt-alpha, FLUX, and SANA; this reproduction uses a small cross-attention diffusion transformer so the localization procedure can be trained and evaluated within budget.
- Data scale: the paper's LOCK dataset contains large prompt sets over real-world concepts; this reproduction uses procedural LOCK-style prompts and images with known concept/context factors for lightweight causal evaluation.
- Metrics: the paper uses CLIP, LLaVA, CSD, and FID; this reproduction uses deterministic factor classification to measure the same target-removal and non-target-preservation roles on synthetic images.
