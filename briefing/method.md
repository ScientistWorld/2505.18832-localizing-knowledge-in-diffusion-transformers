# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

The paper introduces a model- and knowledge-agnostic way to rank Diffusion Transformer blocks by how much they carry a target concept, then uses those localized blocks for intervention, personalization, and unlearning.

## Approach

For each target concept, the method runs prompts containing that concept through a text-to-image DiT and computes attention contribution from the target text tokens to image tokens in every block. For a text token, contribution is the norm of the sum over attention heads of the token's attention-weighted value vector after the output projection. Scores are averaged across image tokens, prompts, and seeds; the top-K blocks are selected as the localized concept carriers.

To validate localization, generation is repeated with the original prompt while replacing the text conditioning entering those top-K blocks with the neutral prompt conditioning. For PixArt-style cross-attention this means swapping the cross-attention text input; for MMDiT-style models it means overwriting the text branch representation in selected blocks.

## Main Claims

Primary claim: attention-contribution ranking identifies blocks causally involved in expressing specific knowledge, so intervening on those blocks suppresses the target concept while preserving surrounding content better than broad intervention.

Secondary claims: localized fine-tuning improves DreamBooth-style personalization efficiency and quality, and localized concept unlearning removes target concepts with less memory, less training time, and better preservation than full-model fine-tuning.
