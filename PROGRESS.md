# Progress

## What Works

- Paper analysis completed for the localization method and the PixArt-alpha application settings.
- Implemented a scaled synthetic LOCK-style benchmark with paired concept/neutral prompts.
- Implemented a tiny text-conditioned diffusion transformer with cross-attention blocks.
- Implemented the paper's attention-contribution block ranking on generation trajectories and prompt-neutral block intervention.
- Implemented a random-block baseline and method-agnostic evaluator that reads generated image artifacts.

## Results

- Job `9a0c96b1-de0` trained for 160 epochs successfully and wrote `checkpoints/tiny_dit.pt`, `checkpoints/localization.json`, and `checkpoints/random_blocks.json`, but failed before evaluation due to a sampling bug.
- Job `f5301a9a-0ad` completed end-to-end and wrote `scoring/scores.json`.
- With K=3 localized blocks, clean target accuracy was 0.931 for both methods. Target suppression was weak: random blocks 0.014 and attention-contribution blocks 0.056. Context preservation was 0.597 for random blocks and 0.569 for attention-contribution blocks.
- Job `f5301a9a-0ad` reached `method_runs`: the actual attention-contribution localization and intervention algorithm executed through evaluation, but the K=3 intervention was too weak for the core claim.
- Job `78cde192-bc2` reran the same trained DiT with K=5 localized blocks and a least-contribution control. Attention-contribution blocks achieved target suppression 0.528, versus 0.014 for random blocks and 0.000 for least-contribution blocks.
- The clean generator remained accurate at 0.931 target accuracy. Context preservation was 0.611 for attention-contribution blocks, compared with 0.528 for random blocks and 0.542 for least-contribution blocks. This supports `core_claim` on the scaled benchmark.
- Continuation audit on 2026-05-31 verified the method implementation and fixed standalone evaluation. Recomputed scores are: attention-contribution target suppression 0.528, clean target accuracy 0.931, context preservation 0.618; random blocks target suppression 0.014, context preservation 0.528; least-contribution target suppression 0.000, context preservation 0.542.
- Continuation audit restored `core_claim`: the implementation contains the paper's attention-contribution computation and neutral prompt intervention, and `eval/` remains method-independent.
- Job `f16ee0bb-a27` attempted a K-sweep extension but was orphaned by the scheduler after checkpoint reuse and before writing new artifacts. The final claimed result therefore remains the completed K=5-style `synthetic_lock_localization` experiment already recorded in `scoring/scores.json`.
- Packaging refinement on 2026-05-31 added the two declared diagnostic metrics that were previously absent from `scores.json`: conditional target suppression and neutral-anchor replacement. Recomputed scores show attention-contribution blocks at 0.507 conditional suppression and 1.000 anchor replacement, versus 0.000/0.319 for random blocks and 0.000/0.181 for least-contribution blocks.
- Job `8911ca1f-ff9` regenerated localization and evaluation artifacts after fixing the localization probe to measure attention contribution on generated sampling trajectories. The post-fix scores match the validated core result: attention-contribution target suppression 0.528, conditional suppression 0.507, neutral-anchor replacement 1.000, clean target accuracy 0.931, and context preservation 0.618.

## Remaining

- Further higher milestones would require a successful additional setting such as another seed, a completed K sweep, a larger model/data setting, or downstream localized fine-tuning/unlearning.
- Full PixArt-alpha/FLUX reproduction remains outside the initial budget; the packaged environment is intended as a reusable scaled gym.

## Issues

- Full PixArt-alpha/FLUX/SANA reproduction is too large for an initial 30 GPU-hour budget. The current environment scales the model and data while preserving the paper's localization computation and intervention procedure.
- Audit fixed two issues from the initial scaffold: the evaluator now classifies generated images itself instead of trusting method-produced labels, and the neutral anchor token is included in training so block intervention uses a learned neutral conditioning path.
- Fixed the `prev_alpha.sqrt()` crash in sampling from job `9a0c96b1-de0`; the next job reuses the completed checkpoint and resumes at localization/artifact generation.
- Job `f5301a9a-0ad` showed the first evaluated K=3 intervention is too weak. The next job increases K to 5 and adds a bottom-ranked block control to test whether the contribution ranking itself is meaningful at this scale.
- Job `78cde192-bc2` confirmed that the ranking becomes causally useful at K=5: top-ranked blocks remove target factors substantially more than both controls without collapsing non-target factors.
- Final validation with `python validate.py --compare` passed. The workspace is packaged at `core_claim`.
- Continuation audit found `scripts/evaluate.sh` failed outside the container because `eval/evaluate_localization.py` imported torch. The evaluator now uses only JSON artifacts and standard Python, preserving eval/method separation and making standalone scoring work.
- The unfinished K-sweep extension is now opt-in via `LOCALIZATION_SWEEP_K`; default reproduction scripts run the completed single experiment so future users get the scored environment without triggering the failed long sweep path.
- After adding the missing diagnostic metrics, `python validate.py --compare` passes locally. A CPU smoke job re-ran packaged evaluation and validation in the scheduler environment.
- A later audit found that `method.localize` ranked blocks from noised rendered targets instead of model-generated trajectories. This was fixed to capture contribution during sampling, and job `8911ca1f-ff9` regenerated artifacts successfully. The refreshed scores restore `core_claim`.

## Deviations from Paper

- Model scale: the paper evaluates PixArt-alpha, FLUX, and SANA; this reproduction uses a small cross-attention diffusion transformer so the localization procedure can be trained and evaluated within budget.
- Data scale: the paper's LOCK dataset contains large prompt sets over real-world concepts; this reproduction uses procedural LOCK-style prompts and images with known concept/context factors for lightweight causal evaluation.
- Metrics: the paper uses CLIP, LLaVA, CSD, and FID; this reproduction uses deterministic factor classification to measure the same target-removal and non-target-preservation roles on synthetic images.
