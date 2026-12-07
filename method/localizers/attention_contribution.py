"""Reference localizer: per-concept attention-contribution ranking (the paper's method).

Interface used by the evaluators for every file in ``method/localizers``:

    localize(handle, request) -> list of all block indices, most concept-carrying first

``request`` holds the concept prompts, their neutral counterparts, the position
of the concept token and the per-concept budget; ``handle.generate`` produces
images and internal traces (see ``data/generator.py:LocalHandle``).
"""

from method.contribution import attention_contribution_scores, rank_blocks


def localize(handle, request):
    return rank_blocks(attention_contribution_scores(handle, request))
