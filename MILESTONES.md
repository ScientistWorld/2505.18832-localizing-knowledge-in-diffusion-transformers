# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-31 19:29] - core_claim
- Implemented the paper's attention-contribution localization computation in a DiT-style cross-attention model.
- Ran causal prompt-neutral block intervention on the selected blocks and scored target suppression with non-target preservation.
- Reproduced the core claim on the scaled synthetic LOCK benchmark: attention-contribution blocks achieved 0.528 target suppression versus 0.014 for random blocks and 0.000 for least-contribution blocks, with better context preservation than both controls.

### [2026-05-31 19:31] - core_claim
- Audited the continuation workspace from the reset `method_runs` milestone.
- Confirmed the implementation contains the paper's attention-contribution block ranking and neutral-prompt intervention rather than an input-output surrogate.
- Fixed standalone evaluation by removing the evaluator's torch dependency; `scripts/evaluate.sh checkpoints/eval_artifacts.json` and `python validate.py --compare` now pass in the base workspace Python.

## Stop Justification
- Completed at milestone `core_claim`.
