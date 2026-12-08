# Research Direction

## Research Problem
Localize where a text-to-image diffusion transformer stores a given concept: rank its blocks so that withholding the concept from the top few blocks removes it from the generated images, while the model's other concepts survive. The ranking must be found from a small number of generations per concept.

## Core Contribution
Work must stay about block-level knowledge localization in DiT-style generators. Improvements may make the ranking more causally accurate (the concept disappears with fewer blocks). They may make it more specific (blocks shared by many concepts are not chosen for one of them) or more sample-efficient within the fixed budget.

## Approach Scope
Allowed: any localization signal the handle exposes (attention-based signals, contrastive comparisons against the neutral prompt, other concepts' prompts as references, interventions on chosen blocks within the budget, or combinations), aggregation rules, and how the budget is spent across prompts, seeds and interventions.

## Out of Bounds
- Reading the hidden generators, the evaluator or its seeds, or bypassing the handle or its budget.
- Recovering a generator's internal layout from how the gym's generators were built rather than from the model itself.
- Retraining, fine-tuning or swapping the generator.
- Changing the evaluator, the K sweep or the scoring.
