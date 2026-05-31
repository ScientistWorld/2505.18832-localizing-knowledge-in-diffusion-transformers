# Problem Definition

## Research Question

Where does a text-to-image generative transformer store and use specific semantic knowledge, and can those internal locations be identified well enough to intervene on one concept without broadly damaging unrelated content?

## Why It Matters

Reliable concept localization enables interpretable model editing, targeted personalization, and concept removal with less collateral damage than updating or intervening on the whole model.

## Success Criteria

A successful system identifies a small subset of generative model blocks associated with a target concept. When those blocks are intervened on, target-concept evidence in generated outputs should fall, while non-target prompt attributes and overall generation quality remain substantially preserved.
