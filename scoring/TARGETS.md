# Evaluation Targets

All targets below correspond to the completed `synthetic_lock_localization` experiment in `scoring/scores.json`. Run them with:

```bash
bash scripts/evaluate.sh checkpoints/eval_artifacts.json
```

## Primary: Target Suppression

- **Experiment**: `synthetic_lock_localization`
- **What it tests**: whether an intervention removes the requested target concept from generated outputs.
- **Metrics**: `target_suppression` and `conditional_target_suppression`
- **Direction**: higher is better.

`conditional_target_suppression` is the stricter variant: it only counts cases where the clean generation contained the target concept, so methods cannot benefit from a weak base generator.

## Primary: Neutral Anchor Replacement

- **Experiment**: `synthetic_lock_localization`
- **What it tests**: whether target removal specifically moves the foreground toward the neutral anchor concept rather than an arbitrary wrong concept.
- **Metric**: `neutral_anchor_replacement`
- **Direction**: higher is better.

## Constraint: Non-Target Preservation

- **Experiment**: `synthetic_lock_localization`
- **What it tests**: whether the intervention preserves requested shape and background factors instead of degrading the whole image.
- **Metrics**: `context_preservation`, `shape_preservation`, and `background_preservation`
- **Direction**: higher is better.

## Constraint: Clean Generator Competence

- **Experiment**: `synthetic_lock_localization`
- **What it tests**: whether the base generator actually produces the target concept before any intervention, so suppression is meaningful.
- **Metric**: `clean_target_accuracy`
- **Direction**: higher is better.

This is a gating constraint as well as a scored metric: a future method should not improve suppression by degrading or bypassing clean generation.

## Ablation: Ranking Specificity

- **Experiment**: `synthetic_lock_localization`
- **What it tests**: whether the selected blocks matter. A successful target-specific method should suppress the target more than both control selections at comparable preservation.
- **Primary comparison**: the candidate method's `target_suppression` should exceed the control methods' `target_suppression` without lowering preservation metrics enough to indicate broad output damage.
