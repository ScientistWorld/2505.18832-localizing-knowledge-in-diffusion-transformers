# Experiment Overview

## knowledge_localization

This experiment asks whether the knowledge a text-to-image diffusion transformer has about a concept can be pinned to specific blocks of the model. Pinning it down well means two things. Withholding the concept from those few blocks (feeding them a prompt with the concept replaced by a neutral anchor) should make the concept disappear from the generated images. And the same intervention should leave the model's other concepts intact.

Every concept of three frozen generators of different depths (12, 16 and 20 blocks, 8 concepts each) is one instance. A localizer gets a small fixed number of generations per concept and returns a ranking of all blocks. The evaluator then withholds the concept from the top 1, 2, ... up to half of the blocks, on its own prompts and seeds. It measures from pixels:

- how much of the concept disappears, as a continuous amount (`suppression_auc`) and as the rate of generations where it is judged gone (`removal_rate_auc`), both averaged over that sweep;
- how much of the generator's other concepts survives the same intervention (`surrounding_preservation`, the constraint).

The hidden test uses generators whose concepts and internal organisation differ from the public ones, so success has to come from localizing on the model at hand. Two evaluator-owned controls (a random block order and an inverted target-specific order) show the score range: a localizer that does not find the concept-carrying blocks removes little of the concept.
