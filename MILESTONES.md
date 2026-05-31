# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-31 00:00] - method_runs
- Implemented a scaled text-conditioned diffusion transformer and the paper's attention-contribution localization computation.
- Ran end-to-end training, localization, intervention artifact generation, and evaluation.

### [2026-05-31 00:00] - core_claim
- K=5 attention-contribution blocks suppressed the target concept substantially more than random blocks and least-contribution blocks.
- Clean target accuracy remained high and non-target shape/background preservation stayed competitive, supporting the core localization/intervention claim on the scaled benchmark.

## Stop Justification
- Finalizing at `core_claim`. The completed scored experiment demonstrates the paper's core causal localization claim in a scaled synthetic DiT setting: top attention-contribution blocks suppress the target concept far more than random or least-contribution block controls while preserving non-target factors. A follow-up K-sweep job intended to extend this to `core_claim_plus` was orphaned by the scheduler before artifact generation completed, so no additional setting is claimed.
