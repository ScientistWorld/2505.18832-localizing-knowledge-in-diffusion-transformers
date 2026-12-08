# Baselines

The two controls are owned by the evaluator (`eval/*/harness.py`), so no file a
method can edit moves them:

- `random_ranking`: a random block order per concept (3 fixed draws, averaged).
- `least_contribution`: blocks ordered from the lowest concept-token attention
  contribution, computed by the evaluator from the same per-concept generation
  budget a localizer gets.

Both appear in `scoring/scores_{train,test}.json` after `bash scripts/evaluate_train.sh`
and `bash scripts/evaluate_test.sh`.  Extra comparison localizers may be placed in
`baseline/localizers/*.py` (same interface as `method/localizers/`); they are run
and reported like any method.
