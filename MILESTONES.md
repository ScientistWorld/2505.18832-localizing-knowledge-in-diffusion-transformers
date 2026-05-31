# Reproduction Milestones

**Current: method_runs**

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

## Stop Justification
- Not stopped. Regenerating artifacts after the localization-procedure fix.
