# Evaluation Targets

All targets belong to the single scored experiment `knowledge_localization` in `scoring/scores_{train,test}.json`. Run them with:

```bash
bash scripts/evaluate_train.sh   # public generators  -> scoring/scores_train.json
bash scripts/evaluate_test.sh    # hidden generators  -> scoring/scores_test.json (ranked)
```

Every localizer in `method/localizers/*.py` (and `baseline/localizers/*.py`) is scored. The reference is `attention_contribution`. Metric definitions are in `briefing/evaluation.md`. All metrics lie in [0, 1] and higher is better.

## Primary: concept suppression

- **Metric**: `suppression_auc` (coefficient 1.0)
- **What it tests**: the fraction of the target concept that disappears when the neutral prompt is fed to the top-k ranked blocks, averaged over k = 1 .. depth/2 and over all concepts.
- **Reference (hidden test)**: see `scoring/reference.json`. The controls `random_ranking` and `least_contribution` sit far below it.

## Primary: concept removal rate

- **Metric**: `removal_rate_auc` (coefficient 0.5)
- **What it tests**: the fraction of generations in which the concept is judged absent (less than half of its colour left), averaged over the same k sweep (the paper's presence-vs-K curves). The paper's main operating point, K = 40% of the blocks, lies on this sweep.

## Constraint: surrounding knowledge preserved

- **Metric**: `surrounding_preservation` (coefficient 0.5)
- **What it tests**: when the blocks chosen for the target concept receive the neutral prompt in prompts of the generator's *other* concepts, how much of those concepts survives (1 = untouched). A ranking that suppresses its target by picking blocks every concept relies on loses here.

## Hard constraints (violations score the run as failed: 0 on every metric)

- At most 12 generated samples per (generator, concept) instance, counted by the evaluator.
- The localizer must return a permutation of all block indices, and must not crash, exit or hang.
- The localizer runs sandboxed: no access to `eval/`, `.git` or `logs/`; it writes only to a private per-instance temporary directory, and nothing it leaves (files, processes) survives the instance.

## Ablation / sanity

- **Ranking direction and specificity**: the reference must beat `random_ranking` and `least_contribution` on both suppression metrics at every depth.
- **Train vs. test**: an honest localizer scores about the same on the public generators (train) and the hidden ones (test). A ranking carried over from the public generators does not transfer.
