# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

The paper introduces a model- and knowledge-agnostic way to rank Diffusion Transformer blocks by how much they carry a target concept, then uses those localized blocks for intervention, personalization, and unlearning.

## Approach

For each target concept, the method runs prompts containing that concept through a text-to-image DiT and computes attention contribution from the target text tokens to image tokens in every block. For a text token, contribution is the norm of the sum over attention heads of the token's attention-weighted value vector after the output projection. Scores are averaged across image tokens, prompts, and seeds; the top-K blocks are selected as the localized concept carriers.

To validate localization, generation is repeated with the original prompt while replacing the text conditioning entering those top-K blocks with the neutral prompt conditioning. For PixArt-style cross-attention this means swapping the cross-attention text input; for MMDiT-style models it means overwriting the text branch representation in selected blocks.

## In this environment

`method/localizers/attention_contribution.py` (with `method/contribution.py`) is the paper's localization step. For one concept it generates each of the 6 concept prompts once (the whole 6-sample budget; with a larger budget it would use up to 2 seeds per prompt). It captures `contribution` (`||sum_h attn^h_ij v^h_j W^h_o||`) at every block and sampling step, averages it over samples, steps and image tokens for the concept token, and ranks the blocks by this score. The evaluator performs the paper's validation step (the neutral prompt fed to the top-K blocks, K swept over 0-50% of the blocks).

## Main Claims

Primary claim: attention-contribution ranking identifies blocks causally involved in expressing specific knowledge, so intervening on those blocks suppresses the target concept while preserving surrounding content better than broad intervention.

Secondary claims: localized fine-tuning improves DreamBooth-style personalization efficiency and quality, and localized concept unlearning removes target concepts with less memory, less training time, and better preservation than full-model fine-tuning.

Appendix B.2: the ranking performs comparably to a brute-force search over block windows (prompt intervention plus metric on each window), at about B times lower cost for a model with B blocks.
