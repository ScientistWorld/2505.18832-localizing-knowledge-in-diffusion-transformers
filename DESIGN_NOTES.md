# Train/Test Evaluation Design Notes

## Checks Performed

- Compared `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`; the test script calls `eval.test.evaluate` and writes `scoring/scores_test.json`.
- Grepped the split evaluators for cross-imports and method imports; both slices remain method-agnostic and read only generated artifact JSON.
- Checked for hardcoded method defaults; both scripts take an artifact path and evaluate the method entries present in that artifact.
- Checked for forbidden paper-agreement metric names and formulas in the active train/test metric additions; scoring remains based on scientific quantities, not distance from published numbers.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- Ran `bash -n` on both split scripts.

## Changes Made

- Added `conditional_target_suppression` to both train and test evaluators. This measures target removal only on examples where the clean image was classified as containing the requested target, reducing the shortcut where poor clean generation makes suppression look good.
- Added `neutral_anchor_replacement` to both train and test evaluators. This checks whether the intervened foreground is closest to the neutral object anchor rather than merely any non-target concept color, closing a visible shortcut in the previous `target_suppression` metric.
- Added explicit top-level `slice` markers to train and test score outputs.
- Updated `scoring/reference.json` metric entries with required descriptions and added the two new anti-shortcut metrics. Coefficients now put more weight on genuine removal plus neutral replacement while retaining clean-generation and context-preservation constraints.

## Runtime Concerns For Runner Iteration

- The new neutral-anchor metric uses the same procedural color palette as the dataset and should be checked on actual artifacts to ensure it is not too strict for partially neutralized outputs.
- The split still relies on repeated prompt/context artifacts or the deterministic hash fallback. If a future artifact file is very small, train/test variance may be high even though the split logic is balanced.
- `evaluate_test.sh` optionally aligns method keys to `scores_train.json`; runner should confirm this remains compatible with the benchmark harness when train scores are absent.
