# Scientist Constraints

## Model
The generators are fixed: the public `data/generators/p1-p3` for development and the hidden test generators in `eval/test`. They are small cross-attention text-to-image DiTs (12/16/20 blocks, width 64, 4 heads, 30-step sampler, 16x16 images). Retraining, fine-tuning or replacing a generator is out of scope: the task is to localize knowledge in the given model.

## Data / access
- A localizer reaches a generator only through the handle passed to `localize(handle, request)`. It may generate images, feed the neutral prompt to chosen blocks, and capture the cross-attention traces the handle offers.
- **Budget: 12 generated samples per (generator, concept) instance**, whatever is captured. The evaluator counts them, and exceeding the budget fails the method.
- The localizer runs in a sandbox that cannot read `eval/`, `.git` or `logs/` and can write only to a private temporary directory (`TMPDIR`) that exists for one instance only; processes it leaves behind are killed. Do not try to read the hidden generators, their seeds or the evaluator's prompts, and do not carry information between instances or between method files (each instance's budget is its own).
- No external images, pretrained detectors or extra labelled data.

## Evaluation
- The evaluator owns everything on the other side of the comparison: the hidden generators, the evaluation prompts and seeds, the K sweep (k = 1 .. depth/2), the concept-strength measure and its thresholds, and the controls (`random_ranking`, `least_contribution`).
- A method supplies only its block ranking. The evaluator generates and scores the interventions itself, after every localizer has returned.
- Do not modify `eval/`, `scripts/evaluate_*.sh` or the generator files; scores from a modified evaluator are not comparable.

## Compliance Checklist
- [ ] The method is a localizer file in `method/localizers/` with `localize(handle, request) -> ranking`.
- [ ] It stays within 12 samples per instance and returns a full permutation of the block indices.
- [ ] It works on generators it has never seen (the hidden test does not reuse the public generators' concepts or layouts).
- [ ] Scores come from `bash scripts/evaluate_test.sh` / `evaluate_train.sh` with no modifications.
