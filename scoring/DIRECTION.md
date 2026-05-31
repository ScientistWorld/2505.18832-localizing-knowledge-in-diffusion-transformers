# Research Direction

## Research Problem
Improve localization of semantic knowledge inside text-conditioned Diffusion Transformer blocks so targeted interventions remove or edit one concept with minimal collateral effects.

## Core Contribution
The work must remain about internal block localization and targeted intervention in DiT-style generative models. Improvements should make the selected block set more causally precise, more stable across prompts/seeds, or less damaging to non-target content.

## Approach Scope
Allowed work includes alternative internal signals, aggregation rules, prompt-pair construction, block selection criteria, and intervention schedules, as long as the method still localizes concept-relevant DiT blocks and validates those localized blocks through targeted internal intervention.

## Out of Bounds
Do not replace the task with prompt filtering, output post-processing, a separate image classifier gate, or retraining a generator to avoid the concept. Do not switch to an unrelated architecture, use an external detector as the method, or solve the benchmark by degrading all generated content.
