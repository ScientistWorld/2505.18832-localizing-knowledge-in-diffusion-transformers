# Evaluation Targets

All targets below correspond to the completed `synthetic_lock_localization` experiment in `scoring/scores.json`. Run them with:

```bash
bash scripts/evaluate.sh checkpoints/eval_artifacts.json
```

## Primary: Target Suppression

- **Experiment**: `synthetic_lock_localization`
- **What it tests**: whether an intervention removes the requested target concept from generated outputs.
- **Metric**: `target_suppression`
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

## Ablation: Ranking Specificity

- **Experiment**: `synthetic_lock_localization`
- **What it tests**: whether the selected blocks matter. The proposed `attention_contribution` result should suppress the target more than both `random_blocks` and `least_contribution` controls at comparable preservation.
- **Primary comparison**: `attention_contribution.target_suppression` should exceed `random_blocks.target_suppression` and `least_contribution.target_suppression`.
