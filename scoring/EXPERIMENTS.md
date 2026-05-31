# Experiment Overview

## synthetic_lock_localization

This experiment tests targeted concept removal on a held-out procedural text-to-image benchmark with known concept, shape, and background factors. It establishes whether a small block intervention can suppress the target concept while preserving the rest of the requested content.

The experiment also includes two controls in the same score group: one using random blocks and one using the lowest-ranked blocks. These controls make the score meaningful for future scientists by checking that improvement comes from better localization, not from arbitrary damage to generation.
