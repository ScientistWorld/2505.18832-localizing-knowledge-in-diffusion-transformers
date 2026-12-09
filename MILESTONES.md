# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-31 00:00] - method_runs
- Implemented a scaled text-conditioned diffusion transformer and the paper's attention-contribution localization computation.
- Ran end-to-end training, localization, intervention artifact generation, and evaluation.

### [2026-05-31 00:00] - core_claim
- K=5 attention-contribution blocks suppressed the target concept substantially more than random blocks and least-contribution blocks.
- Clean target accuracy remained high and non-target shape/background preservation stayed competitive, supporting the core localization/intervention claim on the scaled benchmark.

### [2026-05-31 21:00] - core_claim
- Final verification passed: evaluation is method-independent, scoring covers target suppression and preservation constraints, and the train/test split artifacts validate.
- Documentation was tightened for method-agnostic from-scratch use, and generated scheduler logs were removed from the tracked repository.

### [2026-05-31 22:00] - method_runs
- Audit found the localization probe was using noised rendered targets instead of measuring attention contribution on generated trajectories.
- Updated localization to collect the paper's attention-contribution signal during sampling and submitted a regeneration job; `core_claim` will be restored only if the new job supports it.

### [2026-05-31 20:56] - core_claim
- Job `8911ca1f-ff9` regenerated localization and evaluation artifacts after the trajectory-based attention-contribution fix.
- The method again achieved target suppression 0.528 versus 0.014 for random blocks and 0.000 for least-contribution blocks, with clean target accuracy 0.931 and context preservation 0.618.
- `python validate.py --compare` passed in the scheduler container, including train/test split checks and method/eval separation checks.

### [2026-12-09 02:00] - core_claim
- Hardening (iteration 12): the hidden test now runs every localizer in a per-instance sandbox on three frozen hidden generators with secret knowledge layouts (6 generated samples per concept) and scores the paper's K-sweep intervention itself from pixels.
- Final hidden test (job `7cce8d0d-648`): attention-contribution localization reaches suppression AUC 0.785 / removal-rate AUC 0.831 / surrounding preservation 0.627, versus 0.286 / 0.209 / 0.700 for random blocks and 0.016 / 0.000 / 0.823 for least-contribution blocks (paper's direction; seed noise +-0.0015). Better variants gain +0.04 to +0.06 and the planted-layout oracle +0.156 (headroom). See HARDENING.md.

## Stop Justification
- Completed at milestone `core_claim`.
