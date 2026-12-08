"""Control: the attention-contribution ranking reversed (least contributing blocks first).

Checks that the ranking direction matters: intervening on the blocks with the
lowest contribution should remove little of the concept.  Self-contained (does
not import ``method/``), so editing the method cannot move this control.
"""

import numpy as np


def localize(handle, request):
    prompts = request["prompts"]
    positions = list(request["target_positions"])
    n_seeds = max(1, min(2, handle.budget_left // len(prompts)))
    batch_prompts, batch_seeds = [], []
    for r in range(n_seeds):
        for i, prompt in enumerate(prompts):
            batch_prompts.append(prompt)
            batch_seeds.append(1000 + 97 * r + i)
    contribution = handle.generate(batch_prompts, batch_seeds, capture=["contribution"])["contribution"]
    scores = contribution[..., positions].mean(axis=(0, 1, 3, 4))  # one score per block
    most_first = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
    return [int(b) for b in most_first[::-1]]
