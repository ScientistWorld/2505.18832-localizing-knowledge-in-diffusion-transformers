# Scientist Constraints

## Model
Use the provided small text-conditioned diffusion transformer benchmark: depth 8, hidden dimension 96, 4 attention heads, 16x16 RGB images, and the checkpoint format produced by `method/train.py`. Increasing depth, width, image resolution, denoising steps, or replacing the generator with a larger pretrained text-to-image model is resource scaling and is out of bounds for direct score comparison.

## Data
Use only the procedural prompt/image factors in `data/synthetic_lock.py` and the fixed held-out evaluation construction used by `method/generate_artifacts.py`: the same concept vocabulary, neutral anchor, shape factors, background factors, seeds, and `MAX_EVAL_EXAMPLES=72` default. Do not add external images, pretrained detectors, or extra labeled concepts for this benchmark.

## Evaluation
The evaluator must read generated artifacts and must not call the localization or generation method. The clean prompt, neutral prompt, target, context, and predictions in `checkpoints/eval_artifacts.json` are the only inputs to `eval/evaluate_localization.py`.

## Compliance Checklist
- [x] Generator scale remains comparable to the provided tiny DiT benchmark.
- [x] No external image data, concept labels, or pretrained detectors are used.
- [x] Evaluation reads artifacts only and does not import from `method/`.
- [x] Reported scores are produced by `scripts/evaluate.sh`.
