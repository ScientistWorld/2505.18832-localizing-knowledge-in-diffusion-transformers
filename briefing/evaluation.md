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
