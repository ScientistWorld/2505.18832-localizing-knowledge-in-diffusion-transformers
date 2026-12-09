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

Where does a text-to-image diffusion transformer store a specific piece of knowledge (a concept named in the prompt), and can the blocks that carry it be identified well enough that intervening on them removes that concept, and only that concept, from the generated images?

## Why It Matters

Reliable concept localization enables interpretable model editing and targeted personalization or unlearning: only the blocks that carry the concept are changed, which is cheaper and does less collateral damage than updating or intervening on the whole model.

## The task in this environment

For every concept of a frozen text-to-image DiT, rank all of its blocks from most to least concept-carrying. Only a small, fixed number of generations per concept may be used to do so. The generators are small cross-attention DiTs over procedural prompts `[concept, shape, background]`; a concept is a foreground colour, and every concept prompt has a neutral counterpart where the concept is replaced by a generic anchor (`object`). The hidden test uses generators that have never been seen, with their own concepts and their own internal organisation, so a ranking cannot be carried over from the public generators.

## Success Criteria

When the neutral prompt is fed to the top-ranked blocks, the target concept should disappear from the generated images with as few blocks as possible. The generator's other concepts should survive the same intervention.

---

# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

The paper introduces a model- and knowledge-agnostic way to rank Diffusion Transformer blocks by how much they carry a target concept, then uses those localized blocks for intervention, personalization, and unlearning.

## Approach

For each target concept, the method runs prompts containing that concept through a text-to-image DiT and computes attention contribution from the target text tokens to image tokens in every block. For a text token, contribution is the norm of the sum over attention heads of the token's attention-weighted value vector after the output projection. Scores are averaged across image tokens, prompts, and seeds; the top-K blocks are selected as the localized concept carriers.

To validate localization, generation is repeated with the original prompt while replacing the text conditioning entering those top-K blocks with the neutral prompt conditioning. For PixArt-style cross-attention this means swapping the cross-attention text input; for MMDiT-style models it means overwriting the text branch representation in selected blocks.

## In this environment

`method/localizers/attention_contribution.py` (with `method/contribution.py`) is the paper's localization step. For one concept it generates each of the 6 concept prompts once (the whole 6-sample budget; with a larger budget it would use up to 2 seeds per prompt). It captures `contribution` (`||sum_h attn^h_ij v^h_j W^h_o||`) at every block and sampling step, averages it over samples, steps and image tokens for the concept token, and ranks the blocks by this score. The evaluator performs the paper's validation step (the neutral prompt fed to the top-K blocks, K swept over 0-50% of the blocks).

## Main Claims

Primary claim: attention-contribution ranking identifies blocks causally involved in expressing specific knowledge, so intervening on those blocks suppresses the target concept while preserving surrounding content better than broad intervention.

Secondary claims: localized fine-tuning improves DreamBooth-style personalization efficiency and quality, and localized concept unlearning removes target concepts with less memory, less training time, and better preservation than full-model fine-tuning.

Appendix B.2: the ranking performs comparably to a brute-force search over block windows (prompt intervention plus metric on each window), at about B times lower cost for a model with B blocks.

---

# Evaluation

How success is measured. This describes only the task interface, the metrics and the protocol, not how the paper solves the problem.

## What is evaluated

A submission is a **localizer**: a Python file `method/localizers/<name>.py` with

```python
def localize(handle, request) -> list[int]:   # every block index once, most concept-carrying first
```

It is called once per (generator, concept) instance. `request` names the target concept through its prompts: six concept prompts (`[concept, shape, background]` token ids), their neutral counterparts (`[object, shape, background]`, the concept replaced by a generic anchor), the position of the concept token, one prompt (and its neutral counterpart) for each of the generator's other concepts, and the per-instance budget. `handle.generate(prompts, seeds, neutral_prompts=None, intervene_blocks=None, capture=(), capture_steps=None)` is the only access to the generator. It samples images (30-step deterministic sampler, 16x16 RGB). It can feed the neutral prompt to chosen blocks, per sample. It can return internal traces of the cross-attention layers: `contribution`, `contribution_vectors`, `attention`, `values`. **Every generated sample costs one unit of a budget of 6 per instance** (one generation per concept prompt), whatever is captured. A request beyond the budget fails the method. `data/generator.py:LocalHandle` is the same interface in-process, for development on the public generators.

## Protocol (identical on the train slice and the hidden test)

1. Each localizer runs on every concept of every generator in a fresh, sandboxed process. It cannot read `eval/`, `.git` or `logs/`, and can write only to a private temporary directory (`TMPDIR`, also `HOME`) that is created for that one instance and deleted when it returns; any process it leaves running is killed. Nothing persists from one instance, or one localizer file, to the next, so every instance has exactly its own budget. It reaches the generator only through the handle. Generators: train = the public `data/generators/p1-p3` (12, 16 and 20 blocks, 8 concepts each). Test = three hidden generators of the same depths, with their own concept colours and their own knowledge layouts.
2. After every localizer has returned, the evaluator builds its own evaluation prompts and seeds: every shape x background context, 4 seeds each, 36 generations per concept. For each operating point k = 1 .. depth/2 (0-50% of the blocks, as in the paper's K sweeps), it generates every prompt with the neutral prompt fed to the top-k ranked blocks and measures the result from pixels.
3. **Concept strength** of an image is the projection of its foreground colour (median over foreground pixels) on the anchor-to-concept colour axis: 1 = full concept, 0 = anchor (concept gone). An image without a foreground object counts as strength 0 for the target (no removal credit) and as lost for surrounding concepts.

## Metrics (all in [0, 1], higher is better, averaged over all concepts of all generators)

| Metric | Coefficient | Meaning |
|---|---|---|
| `suppression_auc` | 1.0 | Mean over k of the fraction of the concept removed (1 - strength). Area under the suppression-vs-K curve (the paper's CLIP-drop-vs-K curves). |
| `removal_rate_auc` | 0.5 | Mean over k of the fraction of generations judged concept-free (strength < 0.5). Area under the presence-vs-K curve (the paper's LLaVA yes/no curves), as a removal rate. |
| `surrounding_preservation` | 0.5 | **Constraint.** Strength of the generator's *other* concepts when the blocks selected for the target receive the neutral prompt in their prompts (top-k, same k sweep). 1 = untouched. |

The ranking adds up coefficient x improvement over the reference for each metric (each improvement normalised by its spread across ranked attempts), in experiment `knowledge_localization` of `scoring/scores_test.json`.

## Controls

Both are computed by the evaluator itself:
- `random_ranking`: a random block order per concept (3 fixed draws, averaged).
- `least_contribution`: a target-specific signal read in the wrong direction (blocks least associated with the concept first).

A useful localizer removes much more of the target than both at every k, while keeping the other concepts.

## Failure handling

The run scores worst values (0 on every metric) if the localizer crashes, exits, hangs until the job is killed, returns something that is not a permutation of all block indices, or exceeds the budget on any instance. Worst values for every method on disk are written before the evaluator starts. Any stale scores file is deleted.

## Commands

```bash
bash scripts/evaluate_train.sh   # public generators   -> scoring/scores_train.json
bash scripts/evaluate_test.sh    # hidden generators   -> scoring/scores_test.json (no arguments; every method on disk)
bash scripts/evaluate.sh         # same as train       -> scoring/scores.json
```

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

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim` | **Status**: error
- **Working time**: 33m | **GPU**: 2.0h
- **Jobs**: 2 total (2 completed, 0 failed)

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
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 20m | **GPU**: 2.6h
- **Jobs**: 7 total (5 completed, 0 failed)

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

### [2026-12-09 02:00] - core_claim
- Hardening (iteration 12): the hidden test now runs every localizer in a per-instance sandbox on three frozen hidden generators with secret knowledge layouts (6 generated samples per concept) and scores the paper's K-sweep intervention itself from pixels.
- Final hidden test (job `7cce8d0d-648`): attention-contribution localization reaches suppression AUC 0.785 / removal-rate AUC 0.831 / surrounding preservation 0.627, versus 0.286 / 0.209 / 0.700 for random blocks and 0.016 / 0.000 / 0.823 for least-contribution blocks (paper's direction; seed noise +-0.0015). Better variants gain +0.04 to +0.06 and the planted-layout oracle +0.156 (headroom). See HARDENING.md.

</details>


---

# Reproduction Milestones

**Current: core_claim**

## Stop Justification
- Completed at milestone `core_claim`.
