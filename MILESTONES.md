# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-31 00:00] - none
- Read the paper and identified the core algorithm: attention-contribution localization over DiT blocks followed by neutral-prompt block intervention.
- Implemented the scaled reproduction scaffold but have not yet run it on a compute node.

### [2026-05-31 00:00] - none
- Audited the continuation workspace and found no completed job outputs.
- Fixed evaluation artifact integrity and trained-neutral-anchor coverage before resubmitting.

### [2026-05-31 19:20] - none
- Job `9a0c96b1-de0` completed training and localization artifacts but failed during sampling before evaluation.
- Fixed the sampler bug and prepared a checkpoint-reuse run.

### [2026-05-31 19:45] - method_runs
- Job `f5301a9a-0ad` completed end-to-end: checkpoint reuse, attention-contribution localization, block intervention artifact generation, independent evaluation, and `validate.py --compare`.
- Reproduced clean generation accuracy was 0.931, confirming the scaled DiT learned the target concepts, but target suppression was only 0.056 for attention-contribution intervention, so this does not yet support `core_claim`.
- Added a stronger K=5 intervention run and a least-contribution block control for the next job.

### [2026-05-31 19:26] - core_claim
- Job `78cde192-bc2` completed K=5 localization, generated artifacts for attention-ranked, random, and least-contribution block interventions, and passed `validate.py --compare`.
- Attention-contribution intervention suppressed the target in 0.528 of evaluated generations while random blocks suppressed only 0.014 and least-contribution blocks suppressed 0.000.
- Clean target accuracy stayed 0.931 and context preservation remained comparable or better than controls, supporting the paper's core claim on the scaled benchmark.

## Stop Justification
- Completed at milestone `core_claim`.
