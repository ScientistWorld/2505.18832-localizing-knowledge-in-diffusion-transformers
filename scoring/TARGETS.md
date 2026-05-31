# Evaluation Targets

## Primary: synthetic_lock_localization_k3, synthetic_lock_localization_k5, synthetic_lock_localization_k6
Tests whether intervening on a small selected set of blocks suppresses the target concept in generated outputs across multiple intervention sizes.
- **Metric**: `target_suppression` (higher is better)

## Constraint: synthetic_lock_localization_k3, synthetic_lock_localization_k5, synthetic_lock_localization_k6
Tests whether the same intervention preserves non-target prompt factors rather than simply degrading the whole output.
- **Metrics**: `context_preservation`, `shape_preservation`, and `background_preservation` (higher is better)

## Sanity: synthetic_lock_localization_k3, synthetic_lock_localization_k5, synthetic_lock_localization_k6
Tests whether the base generator learned the target concept before intervention.
- **Metric**: `clean_target_accuracy` (higher is better)
