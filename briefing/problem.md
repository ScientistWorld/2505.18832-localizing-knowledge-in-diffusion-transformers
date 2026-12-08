# Problem Definition

## Research Question

Where does a text-to-image diffusion transformer store a specific piece of knowledge (a concept named in the prompt), and can the blocks that carry it be identified well enough that intervening on them removes that concept, and only that concept, from the generated images?

## Why It Matters

Reliable concept localization enables interpretable model editing and targeted personalization or unlearning: only the blocks that carry the concept are changed, which is cheaper and does less collateral damage than updating or intervening on the whole model.

## The task in this environment

For every concept of a frozen text-to-image DiT, rank all of its blocks from most to least concept-carrying. Only a small, fixed number of generations per concept may be used to do so. The generators are small cross-attention DiTs over procedural prompts `[concept, shape, background]`; a concept is a foreground colour, and every concept prompt has a neutral counterpart where the concept is replaced by a generic anchor (`object`). The hidden test uses generators that have never been seen, with their own concepts and their own internal organisation, so a ranking cannot be carried over from the public generators.

## Success Criteria

When the neutral prompt is fed to the top-ranked blocks, the target concept should disappear from the generated images with as few blocks as possible. The generator's other concepts should survive the same intervention.
