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

## Stop Justification
- Final verification passed at `core_claim`. Higher milestones would require additional settings beyond the validated scaled benchmark.
