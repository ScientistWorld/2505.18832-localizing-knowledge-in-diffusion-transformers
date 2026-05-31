# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

The paper evaluates whether generated images still express a target concept after intervention. It uses CLIP similarity to target text for general semantic concepts, LLaVA question answering for yes/no concept presence, CSD for artistic style consistency, and FID/CLIP-based identity scores in downstream editing tasks. Lower target-concept presence after intervention is better, but preservation metrics such as surrounding identity, anchor alignment, prompt alignment, and FID must not degrade.

This reproduction uses a scaled synthetic benchmark with known image factors. The evaluator reports target suppression after intervention, clean target accuracy before intervention, and preservation of non-target shape/background factors after intervention.

## Baselines and Targets

Appendix B.2 reports that, on PixArt-alpha with K=6, exhaustive contiguous-window localization changes CLIP from 0.2255 to 0.2023 and CSD from 0.8481 to 0.7669. The proposed localization changes CLIP from 0.2255 to 0.2061 and CSD from 0.8481 to 0.7781 while avoiding the exhaustive search over all 28 windows. The main benchmark target is therefore comparable target suppression with far fewer localization evaluations and strong preservation of non-target content.

## Evaluation Protocol

Use paired prompts containing a target concept and a neutral prompt where only the target is replaced by an anchor. Generate clean outputs and outputs with the candidate intervention applied using fixed seeds. Score target-concept presence and non-target factor preservation on held-out prompt combinations. Evaluation reads generated artifacts from `checkpoints/eval_artifacts.json` and writes `scoring/scores.json`.
