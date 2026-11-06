# Localizing Knowledge in Diffusion Transformers

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2505.18832"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2505.18832-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2505.18832](https://arxiv.org/abs/2505.18832) |
|:---|:---|
| **Domain** | Computer Vision / Text-to-Image Diffusion / Interpretability |
| **TL;DR** | The paper localizes semantic knowledge in DiT blocks using attention contribution, enabling targeted intervention and fine-tuning. |

## Summary

The paper studies where text-to-image Diffusion Transformers encode concepts such as artists, characters, landmarks, and animals. It ranks blocks using token-to-image attention contribution and validates the result by replacing selected blocks' concept conditioning with neutral conditioning. The authors report that localized blocks are causally tied to target concept expression and that localized fine-tuning improves personalization and unlearning efficiency while preserving unrelated content.

## Problem

Where does a text-to-image generative transformer store and use specific semantic knowledge, and can those internal locations be identified well enough to intervene on one concept without broadly damaging unrelated content?

## The paper's method

The paper introduces a model- and knowledge-agnostic way to rank Diffusion Transformer blocks by how much they carry a target concept, then uses those localized blocks for intervention, personalization, and unlearning.

## Key results of the paper

- Appendix B.2 reports attention-contribution localization close to exhaustive brute-force localization at 28x lower search cost on PixArt-alpha.
- PixArt-alpha has 28 blocks, FLUX has 57, and SANA has 10; the paper evaluates K up to roughly 50% of blocks, with K=40% in the main heatmaps.
- Downstream PixArt-alpha experiments use K=9 blocks for personalization and K=5 blocks for unlearning, reporting 15-20% speedup and about 30% memory reduction for unlearning.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-sol-xhigh` | +233.4 |
| `gpt-5.5-xhigh` | +30.7 |
| `gpt-5.6-luna-xhigh` | +12.6 |
| `gpt-5.6-terra-xhigh` | -114.2 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2505.18832 --mode innovate --agent claude-code
sw evaluate 2505.18832
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

