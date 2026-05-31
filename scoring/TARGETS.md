# Evaluation Targets

## Primary: synthetic_lock_localization
Tests whether intervening on a small selected set of blocks suppresses the target concept in generated outputs.
- **Metric**: `target_suppression` (higher is better)

## Constraint: synthetic_lock_localization
Tests whether the same intervention preserves non-target prompt factors rather than simply degrading the whole output.
- **Metrics**: `context_preservation`, `shape_preservation`, and `background_preservation` (higher is better)

## Sanity: synthetic_lock_localization
Tests whether the base generator learned the target concept before intervention.
- **Metric**: `clean_target_accuracy` (higher is better)
