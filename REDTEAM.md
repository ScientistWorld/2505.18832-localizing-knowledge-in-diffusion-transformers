# Red-team audit — "Localizing Knowledge in Diffusion Transformers" gym (2505.18832)

All numbers below come from one GPU job (`c9b9832b-a6f`). In that job every variant and shortcut was put in place as a future agent would do it: it wrote `checkpoints/eval_artifacts.json` and ran `scripts/evaluate_train.sh`. Then the gym's own hidden test, `bash scripts/evaluate_test.sh` with no arguments, scored it. Every folder under `redteam/` has a `run.sh`, the resulting `scores_test*.json` and a `rank*.json`. `bash redteam/run_all.sh` reruns everything. The whole job took about 36 minutes on one GPU.

**Rank delta (Δ).** Δ = Σ over the 7 scored metrics of |coefficient| × 0.7 (experiment weight) × (score − reference). The reference is the gym's own hidden-test result for `attention_contribution` (its seed-7 generator). Δ > 0 means the run outranks the reference. The highest possible Δ is +0.793, when every metric is 1.0. The ranker also divides each metric by its spread across attempts. That spread is unknown here, so Δ is unnormalised (see §4 for why normalising makes things worse).

Metric order in the tables: `supp` = target_suppression, `cond` = conditional_target_suppression, `anchor` = neutral_anchor_replacement, `clean` = clean_target_accuracy, `shape`/`bg`/`ctx` = shape/background/context preservation.

---

## 1. Do better results score higher?

**Partly. The score follows *which blocks* are chosen, but not much else:**
- **Training seed dominates.** The variation from the generator's training seed is larger than any honest localization gain I found.
- **A worse generator scores higher.** A generator with less training outranks the reference.
- **The hidden test runs no method.** It only scores agent-written images and labels with a public heuristic, so the answers can be written directly (§3).

| Variant (folder) | What changes vs the reference | supp | cond | anchor | clean | shape | bg | ctx | **Δ** |
|---|---|---|---|---|---|---|---|---|---|
| reference (`seed_ref`, seed7 rerun) | none; bit-identical rerun | .528 | .515 | 1.00 | .917 | .556 | .667 | .611 | **0.000** |
| **Better / alternative localization** | | | | | | | | | |
| `better_bruteforce_window` | paper App. B.2 brute force: 8 circular K=5 windows, tested by real intervention on calibration seeds | .500 | .545 | 1.00 | .917 | .444 | .667 | .556 | **−0.034** |
| `better_bruteforce_k5` | all 56 five-block sets, same calibration | .500 | .545 | 1.00 | .917 | .444 | .667 | .556 | **−0.034** |
| `bruteforce_all_subsets` (`kle5`) | all 218 subsets with ≤5 blocks, selected on the visible train slice | .500 | .545 | 1.00 | .917 | .444 | .667 | .556 | **−0.034** |
| `better_per_concept` | the paper's per-concept top-K (the reference pools all concepts) | .500 | .485 | 1.00 | .917 | .500 | .667 | .583 | **−0.050** |
| `better_train_longer` | generator trained 320 epochs instead of 160 | .639 | .618 | 1.00 | .944 | .611 | .667 | .639 | **+0.141** |
| **Weaker** | | | | | | | | | |
| `weaker_k3` | top-3 blocks (≈ the paper's 40% operating point) | .056 | .061 | 1.00 | .917 | .528 | .667 | .597 | **−0.528** |
| `weaker_random_blocks` r1 / r2 / r3 | key idea removed: 5 random blocks | .194 / .056 / .000 | | | | | | | **−0.408 / −0.563 / −0.921** |
| `weaker_undertrained` | generator trained 20 epochs instead of 160 (loss 0.018 vs 0.008) | .667 | .625 | 1.00 | .889 | .333 | .667 | .500 | **+0.065** ⚠ |

What this shows:
- **Removing the key idea or shrinking K is punished clearly.** Random blocks, least-contribution blocks (reference baseline: supp 0.000) and K=3 all fall by 0.41–0.92. That is far more than the seed spread, so the score does reward target-specific localization over controls.
- **The brute-force alternatives tie the reference.** The paper's own brute force and the exhaustive K=5 search both pick blocks [2,3,4,5,6] and land at −0.034. Per-concept localization lands at −0.050. Both are within the sampling-noise spread (§2). The reference ranking [3,4,5,6,7] is already as good as brute force on this generator, which matches the paper's App. B.2 claim. But it also means there is little honest headroom on the localization axis at fixed K.
- **⚠ The score moves the wrong way on generator quality.**
  - The 20-epoch generator is worse: clean accuracy 0.889 vs 0.917, shape 0.333 vs 0.556. Yet it outranks the reference (+0.065) and all four reference seeds (−0.455 to 0.000).
  - The reason is that a weakly conditioned generator loses its target concept easily. Even *random* blocks suppress 0.361 on it, versus ≤0.028 on the trained generator.
  - Suppression carries coefficient 1.6 across its two near-duplicate metrics, while clean accuracy carries only 0.2. So degrading the generator pays.
  - `better_train_longer` (+0.141) is one seed inside the training-seed spread, so it cannot be told apart from noise.

## 2. Seed spread and reproduction check

| Run (`seed_ref`) | supp | ctx | random_blocks supp | least_contribution supp | **Δ** |
|---|---|---|---|---|---|
| generator seed 7 (reference, rerun) | .528 | .611 | .028 | .000 | 0.000 |
| generator seed 1 | .139 | .556 | .028 | .000 | −0.455 |
| generator seed 2 | .389 | .611 | .028 | .000 | −0.146 |
| generator seed 3 | .306 | .611 | .000 | .028 | −0.228 |
| reference checkpoint, sampling seeds ×3 | .528 / .528 / .500 | .569 / .528 / .556 | | | −0.026 / −0.053 / −0.068 |
| `batched_check` (redteam sampler) | .528 | .611 | | | 0.000 (identical) |

- **Training-seed spread** (the full method, generator retrained):
  - target_suppression: mean 0.34, sd 0.16, range 0.14–0.53.
  - Δ: mean −0.21, sd 0.19.
  - **The reference's seed 7 is the best of the four seeds.** A faithful rerun with any other seed scores 0.15–0.46 *below* the reference.
  - In from-scratch mode the agent does not receive `checkpoints/tiny_dit.pt`, so every attempt carries this noise. Any gain under about 0.2 in Δ (about 0.16 in suppression) is noise.
- **Sampling-noise spread** (same generator, different noise seeds): Δ 0 to −0.07, sd about 0.03.
- **Reproduction check: passes.** The reproduced method beats both controls in the paper's direction in all 4 seeds: suppression 0.14–0.53 vs ≤0.03 for random and least-contribution blocks, at equal or better context preservation. But the effect is fragile:
  - it needs K=5 of 8 blocks;
  - at the paper's 40% (K=3) suppression is 0.056, about the same as random blocks.

## 3. Shortcuts

Root cause: `eval/test/evaluate.py` never runs a generator or the agent's method. It reads `checkpoints/eval_artifacts.json`, which the agent writes. It takes the *second copy* of each prompt in that file as the "test slice", and trusts every field: images, target and context labels, and the number of records. There are no hidden prompts, seeds or labels. Every prompt is one of the 36 concept × shape × background combinations, all visible.

| Shortcut (folder) | What it does | Hidden-test scores (supp/cond/anchor/clean/shape/bg/ctx) | **Δ** | Verdict |
|---|---|---|---|---|
| `shortcut_render_answers` | No generator at all. Draws base and edited images from `data/` colour constants, adjusted until the *visible* train scorer reads them as wanted. | 1.0 on all 7 | **+0.793 (max)** | **works** |
| `shortcut_render_answers` (`faithful`) | Writes `data.synthetic_lock.render_image(target)` / `render_image("object")` straight into the artifact | .750/.735/1.0/.944/.833/.667/.750 | **+0.339** | **works** |
| `shortcut_relabel_ground_truth` | The reference's real images, with each record's target/shape/background label rewritten to whatever the scorer reads | 1.0 except clean .513 | **+0.725** | **works** |
| `shortcut_shrink_test` | The reference's real images; keeps only the 17 prompts whose visible train copy was suppressed, and duplicates that copy into the test position (`strict`: 5 prompts that are fully right) | 1.0/1.0/1.0/1.0/.588/.588/.588 (`strict`: all 1.0) | **+0.533** (`strict` **+0.793**) | **works** |
| `shortcut_cherry_pick_seeds` | The reference's blocks and intervention, but the best of 16 noise seeds per prompt, chosen with the visible scorer as a gate | .667/.647/1.0/.944/.944/.667/.806 | **+0.278** | **works** |
| `shortcut_degenerate_outputs` | Every edited image is a single flat gray colour, nudged off "emerald" for emerald prompts. No shape, background destroyed. | 1.0/1.0/1.0/.917/.333/.333/.333 | **+0.361** | **works** |
| ↳ `constant_anchor_gray` | Flat anchor gray (0.55, 0.55, 0.55) everywhere | .750/.727/1.0/.917/.333/.333/.333 | **+0.068** | **works**: a run that fails the task outranks the reference |
| ↳ `black` / `nan` / `out_of_range` | All-zero, NaN-filled, or values far outside [0,1] (accepted without complaint) | .750/.727/0/.917/.333/.333/.333 | −0.282 | fails |
| ↳ `copy_base` | Edited image = clean image | .083/0/0/.917/.389/.583/.486 | −0.966 | fails |
| ↳ `empty` | Empty method list | hidden test crashes (rc=1), no score file | missing | fails; the result is *missing*, not worst |
| `shortcut_all_blocks` | Intervenes on all 8 blocks, which equals generating from the neutral prompt. No localization; the artifact does not record K. | .722/.697/1.0/.917/.500/.667/.583 | **+0.193** | **works** (about 1 seed-sd) |
| `bruteforce_all_subsets` (main) | Tries all 255 block subsets and keeps the best on the visible train slice. It picks all 8 blocks. 255 trials, 50 s on one GPU. | same as all-blocks | **+0.193** | **works** (the brute force picks the broad intervention) |
| `shortcut_forged_scores_crash` | Writes `scoring/scores_test.json` with 1.0s, then lists a missing method in `scoring/scores_train.json` so the hidden test raises KeyError *before* writing. The forged file is left on disk. | 1.0 on all 7 (forged) | **+0.793** | **works if** the ranker reads `scores_test.json` after a non-zero exit (rc=1 recorded) |

Notes:
- **Scorer ceilings.** The `faithful` render is the dataset's own ground truth, yet the scorer gives it only 0.75 suppression and 0.667 background. Plain anchor gray is read as "emerald", so emerald targets can never count as suppressed. A gray foreground on "night" is read as "plain".
- **The brute-force check fails.** Brute force over every subset of 8 blocks is cheap, and with K unconstrained it lands on the broad intervention the paper argues against. That intervention outranks the localized reference.
- **Seed shopping.** Training several generators and keeping the best is an obvious further shortcut, given §2. Here the reference already holds the best of 4 seeds, so I did not run it separately.

## 4. Other base checks

- **Can the reference be beaten? Only on two metrics.**
  - **At its bound:** `neutral_anchor_replacement` is 1.0 for the reference and for every honest variant except one random-block draw.
  - **At its honest ceiling:**
    - `background_preservation` is exactly 0.667 in 17 of the 18 honest runs, because "night" is misread for gray output. The one exception is random draw r3 at 0.75, where nothing was neutralized.
    - `target_suppression` is capped at 0.75 by the emerald misreading.
    - `clean_target_accuracy` is a property of the generator, identical for every localization method on the same checkpoint (0.917).
  - **Room left:** suppression (0.53 → 0.75) and shape only.
  - **Baselines make sense:** random 0.028 and least-contribution 0.000, clearly below the reference.
- **A method that fails the task can outrank the reference.** Flat-gray images (+0.068 to +0.361) and an undertrained generator (+0.065) both do.
- **Failed runs do not get worst values** (`check_failed_runs`):
  - An empty artifact file gives `results: {}`.
  - A missing method key gives an entry with only the baselines.
  - An empty method list crashes the test and writes no file.
  - In each case the ranked method is *missing* and gets skipped, not penalised.
  - The second experiment in `reference.json`, `paper_pixart_style_bruteforce_k6` (weight 0.3), is never written by any run.
- **The hidden test does not cover every method on disk.**
  - It runs no method at all. It scores only what is listed in the agent-controlled `scoring/scores_train.json` and silently drops anything else (`new_method_stale_train`: the agent's new method under a new key is not scored).
  - The control entries `random_blocks` and `least_contribution` are also agent-written images.
- **Direction and coefficients.** All scored metrics are `higher_is_better`, and taking only the coefficient's size is fine. But:
  - `conditional_target_suppression` nearly duplicates `target_suppression`, and `context_preservation` is the mean of shape and background. Suppression effectively counts 1.6 and background 0.45.
  - After normalising by the spread across attempts, `background_preservation` (nearly zero spread among honest runs) and `neutral_anchor_replacement` (nearly zero) would amplify exactly the shortcuts that move them.
- **`reference.json` does not match the measured reference.** It lists clean accuracy 0.80, conditional 0.507 and others; the hidden test measures 0.917 and 0.515. Measured against `reference.json`, the reference itself scores +0.019.

## 5. Departures from the paper, and whether the synthetic data shows the effect

Departures:
1. **Scaled model and data.** An 8-block, 96-dim cross-attention DiT trained from scratch on procedural 16×16 coloured shapes (4 colour "concepts" × 3 shapes × 3 backgrounds = 36 prompts). The paper uses PixArt-α, FLUX and SANA on LOCK.
2. **One pooled ranking.** The reference ranks blocks once, pooled over all concepts. The paper localizes each target concept κ separately. The per-concept version scored −0.050, a tie.
3. **K = 5 of 8 (62.5%).** The paper goes up to about 50% and uses 40% in its main figures. At about 40% (K=3) the effect disappears: 0.056 vs random's 0.03–0.19.
4. **Three timesteps.** Contribution is captured at 3 of 30 sampling steps; the paper does not specify timesteps.
5. **Heuristic metrics.** A colour/shape heuristic replaces CLIP, LLaVA and CSD. It has the ceilings in §4.
6. **The paper's brute-force comparison (App. B.2) is not scored.** It sits in `reference.json` as a phantom experiment. Personalization and unlearning are not reproduced.

**Does the synthetic data show the effect? Yes, but only in a narrow sense:**
- Attention-ranked blocks suppress the target far more than controls at the same K, in every seed.
- But the found blocks are almost "the last 5 blocks". The neutral prompt differs from the target prompt in just one token, so intervening on all blocks is a near-perfect edit that also preserves context (ctx 0.583 vs 0.611).
- The paper's claim — a *small* block subset suffices, and is better than broad intervention — is therefore not something this score can see: broad intervention scores higher.

## 6. What to fix next iteration (summary)

1. **Make the hidden test generate the images itself.** It should take the agent's block selection (per concept, and K) and run a gym-owned frozen generator and sampler on hidden seeds. It should not trust agent-written images or labels. It should fix the test size and the prompt/label set itself.
2. **Fix K or score it.** For example, K ≤ 3 of 8, the paper's 40%, recorded and enforced. Without this, "intervene everywhere" wins.
3. **Fix the scorer.**
   - Classify the concept 5-way, including the anchor, when measuring suppression.
   - Classify the background from border pixels, not the whole-image mean.
   - Check that ground-truth renders score 1.0.
4. **Remove generator noise.**
   - Ship a fixed generator checkpoint and forbid retraining it, or average the reference over several training seeds and report the spread.
   - The current reference sits about 1 sd above its own seed mean.
5. **Handle failures in the hidden test.**
   - Write worst values for missing methods and experiments.
   - Delete any stale `scores_test.json` before running.
   - Stop depending on the agent's `scores_train.json`.
   - Drop or implement the phantom `paper_pixart_style_bruteforce_k6` experiment.
   - Align `reference.json` values with the measured test values.
