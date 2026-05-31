# Overview

- **Paper ID:** 2505.18832
- **Title:** Localizing Knowledge in Diffusion Transformers
- **Domain:** Computer Vision / Text-to-Image Diffusion / Interpretability
- **TL;DR:** The paper localizes semantic knowledge in DiT blocks using attention contribution, enabling targeted intervention and fine-tuning.

## Short Summary

The paper studies where text-to-image Diffusion Transformers encode concepts such as artists, characters, landmarks, and animals. It ranks blocks using token-to-image attention contribution and validates the result by replacing selected blocks' concept conditioning with neutral conditioning. The authors report that localized blocks are causally tied to target concept expression and that localized fine-tuning improves personalization and unlearning efficiency while preserving unrelated content.

## Key Results

- Appendix B.2 reports attention-contribution localization close to exhaustive brute-force localization at 28x lower search cost on PixArt-alpha.
- PixArt-alpha has 28 blocks, FLUX has 57, and SANA has 10; the paper evaluates K up to roughly 50% of blocks, with K=40% in the main heatmaps.
- Downstream PixArt-alpha experiments use K=9 blocks for personalization and K=5 blocks for unlearning, reporting 15-20% speedup and about 30% memory reduction for unlearning.
