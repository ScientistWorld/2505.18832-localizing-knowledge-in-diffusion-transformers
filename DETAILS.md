# Overview

- **Paper ID:** 2505.18832
- **Title:** Localizing Knowledge in Diffusion Transformers
- **Domain:** Computer Vision / Text-to-Image Diffusion / Interpretability
- **TL;DR:** The paper localizes semantic knowledge in DiT blocks using attention contribution, enabling targeted intervention and fine-tuning.

## Short Summary

The paper studies where text-to-image Diffusion Transformers encode concepts such as artists, characters, landmarks, and animals. It ranks blocks using token-to-image attention contribution and validates the result by replacing selected blocks' concept conditioning with neutral conditioning. The authors report that localized blocks are causally tied to target concept expression and that localized fine-tuning improves personalization and unlearning efficiency while preserving unrelated content.

## Key Results

- Appendix B.2 reports attention-contribution localization close to exhaustive brute-force localization at 28x lower search cost on PixArt-alpha.
- PixArt-alpha has 28 blocks, FLUX has 57, and SANA has 10; the paper evaluates K up to roughly 50% of blocks, with K=40% in the main heatmaps.
- Downstream PixArt-alpha experiments use K=9 blocks for personalization and K=5 blocks for unlearning, reporting 15-20% speedup and about 30% memory reduction for unlearning.

---

# Problem Definition

## Research Question

Where does a text-to-image generative transformer store and use specific semantic knowledge, and can those internal locations be identified well enough to intervene on one concept without broadly damaging unrelated content?

## Why It Matters

Reliable concept localization enables interpretable model editing, targeted personalization, and concept removal with less collateral damage than updating or intervening on the whole model.

## Success Criteria

A successful system identifies a small subset of generative model blocks associated with a target concept. When those blocks are intervened on, target-concept evidence in generated outputs should fall, while non-target prompt attributes and overall generation quality remain substantially preserved.

---

# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

The paper introduces a model- and knowledge-agnostic way to rank Diffusion Transformer blocks by how much they carry a target concept, then uses those localized blocks for intervention, personalization, and unlearning.

## Approach

For each target concept, the method runs prompts containing that concept through a text-to-image DiT and computes attention contribution from the target text tokens to image tokens in every block. For a text token, contribution is the norm of the sum over attention heads of the token's attention-weighted value vector after the output projection. Scores are averaged across image tokens, prompts, and seeds; the top-K blocks are selected as the localized concept carriers.

To validate localization, generation is repeated with the original prompt while replacing the text conditioning entering those top-K blocks with the neutral prompt conditioning. For PixArt-style cross-attention this means swapping the cross-attention text input; for MMDiT-style models it means overwriting the text branch representation in selected blocks.

## Main Claims

Primary claim: attention-contribution ranking identifies blocks causally involved in expressing specific knowledge, so intervening on those blocks suppresses the target concept while preserving surrounding content better than broad intervention.

Secondary claims: localized fine-tuning improves DreamBooth-style personalization efficiency and quality, and localized concept unlearning removes target concepts with less memory, less training time, and better preservation than full-model fine-tuning.

---

# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

The paper evaluates whether generated images still express a target concept after intervention. It uses CLIP similarity to target text for general semantic concepts, LLaVA question answering for yes/no concept presence, CSD for artistic style consistency, and FID/CLIP-based identity scores in downstream editing tasks. Lower target-concept presence after intervention is better, but preservation metrics such as surrounding identity, anchor alignment, prompt alignment, and FID must not degrade.

This reproduction uses a scaled synthetic benchmark with known image factors. The evaluator reports target suppression after intervention, clean target accuracy before intervention, and preservation of non-target shape/background factors after intervention.

## Baselines and Targets

The benchmark compares a candidate intervention against controls that select internal blocks without using target-specific evidence. A useful solution should remove target-concept evidence more often than these controls while preserving non-target content. The paper also reports external semantic metrics on full text-to-image models; this scaled benchmark uses procedural factors instead so that target removal and preservation can be measured deterministically.

## Evaluation Protocol

Use paired prompts containing a target concept and a neutral prompt where only the target is replaced by an anchor. Generate clean outputs and outputs with the candidate intervention applied using fixed seeds. Score target-concept presence and non-target factor preservation on held-out prompt combinations. Evaluation reads generated artifacts from `checkpoints/eval_artifacts.json` and writes `scoring/scores.json`.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 16m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 16m | **GPU**: 0.1h
- **Jobs**: 3 total (2 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 3 total (2 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-31 19:29] - core_claim
- Implemented the paper's attention-contribution localization computation in a DiT-style cross-attention model.
- Ran causal prompt-neutral block intervention on the selected blocks and scored target suppression with non-target preservation.
- Reproduced the core claim on the scaled synthetic LOCK benchmark: attention-contribution blocks achieved 0.528 target suppression versus 0.014 for random blocks and 0.000 for least-contribution blocks, with better context preservation than both controls.

### [2026-05-31 19:31] - core_claim
- Audited the continuation workspace from the reset `method_runs` milestone.
- Confirmed the implementation contains the paper's attention-contribution block ranking and neutral-prompt intervention rather than an input-output surrogate.
- Fixed standalone evaluation by removing the evaluator's torch dependency; `scripts/evaluate.sh checkpoints/eval_artifacts.json` and `python validate.py --compare` now pass in the base workspace Python.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 21m | **GPU**: 0.0h
- **Jobs**: 4 total (2 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-31 00:00] - method_runs
- Implemented a scaled text-conditioned diffusion transformer and the paper's attention-contribution localization computation.
- Ran end-to-end training, localization, intervention artifact generation, and evaluation.

### [2026-05-31 00:00] - core_claim
- K=5 attention-contribution blocks suppressed the target concept substantially more than random blocks and least-contribution blocks.
- Clean target accuracy remained high and non-target shape/background preservation stayed competitive, supporting the core localization/intervention claim on the scaled benchmark.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 4 total (2 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-31 00:00] - method_runs
- Implemented a scaled text-conditioned diffusion transformer and the paper's attention-contribution localization computation.
- Ran end-to-end training, localization, intervention artifact generation, and evaluation.

### [2026-05-31 00:00] - core_claim
- K=5 attention-contribution blocks suppressed the target concept substantially more than random blocks and least-contribution blocks.
- Clean target accuracy remained high and non-target shape/background preservation stayed competitive, supporting the core localization/intervention claim on the scaled benchmark.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 4 total (2 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-31 00:00] - method_runs
- Implemented a scaled text-conditioned diffusion transformer and the paper's attention-contribution localization computation.
- Ran end-to-end training, localization, intervention artifact generation, and evaluation.

### [2026-05-31 00:00] - core_claim
- K=5 attention-contribution blocks suppressed the target concept substantially more than random blocks and least-contribution blocks.
- Clean target accuracy remained high and non-target shape/background preservation stayed competitive, supporting the core localization/intervention claim on the scaled benchmark.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 6 total (4 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-31 00:00] - method_runs
- Implemented a scaled text-conditioned diffusion transformer and the paper's attention-contribution localization computation.
- Ran end-to-end training, localization, intervention artifact generation, and evaluation.

### [2026-05-31 00:00] - core_claim
- K=5 attention-contribution blocks suppressed the target concept substantially more than random blocks and least-contribution blocks.
- Clean target accuracy remained high and non-target shape/background preservation stayed competitive, supporting the core localization/intervention claim on the scaled benchmark.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 6 total (4 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-31 00:00] - method_runs
- Implemented a scaled text-conditioned diffusion transformer and the paper's attention-contribution localization computation.
- Ran end-to-end training, localization, intervention artifact generation, and evaluation.

### [2026-05-31 00:00] - core_claim
- K=5 attention-contribution blocks suppressed the target concept substantially more than random blocks and least-contribution blocks.
- Clean target accuracy remained high and non-target shape/background preservation stayed competitive, supporting the core localization/intervention claim on the scaled benchmark.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 6 total (4 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-31 00:00] - method_runs
- Implemented a scaled text-conditioned diffusion transformer and the paper's attention-contribution localization computation.
- Ran end-to-end training, localization, intervention artifact generation, and evaluation.

### [2026-05-31 00:00] - core_claim
- K=5 attention-contribution blocks suppressed the target concept substantially more than random blocks and least-contribution blocks.
- Clean target accuracy remained high and non-target shape/background preservation stayed competitive, supporting the core localization/intervention claim on the scaled benchmark.

### [2026-05-31 21:00] - core_claim
- Final verification passed: evaluation is method-independent, scoring covers target suppression and preservation constraints, and the train/test split artifacts validate.
- Documentation was tightened for method-agnostic from-scratch use, and generated scheduler logs were removed from the tracked repository.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 7 total (5 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 13m | **GPU**: 0.6h
- **Jobs**: 1 total (1 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim` | **Status**: error
- **Working time**: 11m | **GPU**: 0.0h
- **Jobs**: 1 total (1 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim**

## Stop Justification
- Completed at milestone `core_claim`.
