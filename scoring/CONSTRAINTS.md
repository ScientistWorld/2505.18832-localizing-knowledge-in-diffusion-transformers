# Scientist Constraints

## Model
Use the provided small text-conditioned diffusion transformer family for this benchmark. Increasing depth, width, image resolution, or replacing the generator with a much larger pretrained text-to-image model is resource scaling and is out of bounds for direct score comparison.

## Data
Use only the procedural prompt/image factors in `data/synthetic_lock.py` and the fixed held-out evaluation construction used by `method/generate_artifacts.py`. Do not add external images, pretrained detectors, or extra labeled concepts for this benchmark.

## Evaluation
The evaluator must read generated artifacts and must not call the localization or generation method. The clean prompt, neutral prompt, target, context, and predictions in `checkpoints/eval_artifacts.json` are the only inputs to `eval/evaluate_localization.py`.

## Compliance Checklist
- [ ] Generator scale remains comparable to the provided tiny DiT benchmark.
- [ ] No external image data, concept labels, or pretrained detectors are used.
- [ ] Evaluation reads artifacts only and does not import from `method/`.
- [ ] Reported scores are produced by `scripts/evaluate.sh`.
