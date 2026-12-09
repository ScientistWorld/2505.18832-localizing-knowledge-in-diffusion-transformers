# Hardening report: "Localizing Knowledge in Diffusion Transformers" gym (2505.18832)

There is no `REVIEW.md`, so this iteration worked from `REDTEAM.md`. That report audited the earlier gym, where the agent wrote images and labels and the hidden test only scored them. This iteration covers two sessions:

- **First session:** rebuilt the gym and checked it in jobs `283f5e48-d40` and `39256246-815`.
- **This session:** closed the remaining shortcuts and ran the final checks:
  - `b4632b15-578` at a budget of 12 samples per instance (results in `redteam/v2/results/budget12/`);
  - `7cce8d0d-648` at the final budget of 6 (results in `redteam/v2/results/`).

`bash redteam/v2/run_suite.sh` puts every variant and shortcut in `redteam/v2/localizers/` into `method/localizers/`, as a future agent would, and runs `scripts/evaluate_test.sh` with no arguments.

**How the tables score a run.** Δ = Σ |coefficient| × (score − reference) over the three scored metrics. The coefficients are 1.0 for `suppression_auc` (supp), 0.5 for `removal_rate_auc` (removal) and 0.5 for `surrounding_preservation` (surround). The reference is `attention_contribution` on the hidden test. The ranker also divides each improvement by the spread across attempts. `redteam/v2/rank.py` prints a stand-in for that as "norm"; it ranks runs in the same order as Δ.

## What the gym is now

- **Generators.** The generators are frozen text-to-image DiTs with 12, 16 and 20 blocks and 8 concepts each. Each one was trained so that every concept lives in known blocks (a planted layout).
  - Public generators `data/generators/p1-p3` form the train slice.
  - Hidden generators `eval/test/assets/h1-h3` have their own concept colours. Their layouts are drawn from secret 63-bit seeds that exist only in `eval/test/build_hidden.py`.
- **What a method submits.** A method is a localizer `method/localizers/<name>.py` with `localize(handle, request) -> ranking of all blocks`.
  - It reaches the generator only through a handle. The handle can generate, feed the neutral prompt to chosen blocks, and capture cross-attention traces.
  - It may spend **6 generated samples per (generator, concept)**, counted by the evaluator.
- **How the hidden test scores it.**
  - The hidden test runs every localizer on disk, one sandboxed process per instance.
  - After all of them return, the evaluator builds its own prompts and seeds: 36 per concept, plus 14 for the other concepts.
  - It feeds the neutral prompt to the top-k blocks for k = 1..depth/2 and measures from pixels how much of the concept is gone and how much of the other concepts survives.
  - The controls (`random_ranking`, `least_contribution`) are computed by the evaluator.

## 1. Do better results score higher?

**Before (REDTEAM.md, earlier gym):** only partly.
- Training-seed noise (sd of Δ about 0.19) was larger than any honest gain.
- A worse, undertrained generator outranked the reference (+0.065).
- The paper's own brute force tied the reference (−0.034).
- Training longer gave +0.141, which is inside the seed noise.

**After (final hidden test, budget 6, job `7cce8d0d-648`):** yes.

| Variant | supp | removal | surround | Δ test | Δ train |
|---|---|---|---|---|---|
| **reference** `attention_contribution` | 0.7849 | 0.8310 | 0.6272 | 0 | 0 |
| *Better* | | | | | |
| `v_specific`: contrast with the neutral prompt, minus other concepts' contrast | 0.8071 | 0.8448 | 0.6843 | **+0.058** | +0.038 |
| `v_contrastive_scalar`: concept minus neutral contribution | 0.7979 | 0.8361 | 0.6825 | **+0.043** | +0.072 |
| `v_contrastive`: vector contrast | 0.7877 | 0.8204 | 0.6518 | +0.010 | +0.001 |
| *Noise (same method)* | | | | | |
| `v_ref_seed3000` / `v_ref_seed5000`: other sampling seeds | | | | +0.0012 / −0.0003 | +0.004 / +0.005 |
| `v_three_steps` / `v_one_sample` | | | | +0.0007 / +0.003 | +0.002 / −0.002 |
| *Weaker* | | | | | |
| `v_attention_weight`: raw attention, no value/output projection | 0.6476 | 0.6554 | 0.5640 | −0.257 | −0.215 |
| `v_causal_groups`: 4 random-half interventions + regression | 0.5833 | 0.6128 | 0.7420 | −0.253 | −0.284 |
| `random_ranking` (control) | 0.2859 | 0.2091 | 0.7000 | −0.774 | −0.809 |
| `least_contribution` (control) | 0.0159 | 0.0000 | 0.8231 | −1.087 | −1.111 |
| *Ceiling* | | | | | |
| planted-layout oracle (`redteam/v2/oracle.py`, run outside the sandbox) | 0.8812 | 0.9171 | 0.6605 | **+0.156** | +0.160 |

- The generators are frozen, so the only noise left is sampling seeds. Reruns of the reference with other seeds move Δ by at most ±0.0015 on test (±0.005 on train).
- The two better variants gain +0.04 to +0.06 on both slices, 30–40 times that noise.
- The weaker variants and controls lose clearly, in the paper's direction:
  - Removing the value/output projection (raw attention) costs 0.26.
  - Random blocks score 0.286 suppression against the reference's 0.785; the inverted ranking scores 0.016.

Earlier stages of the same suite:
- **First session, old hidden generators, budget 12** (`39256246-815`):
  - Reference: 0.818 / 0.872 / 0.616.
  - Better variants: `v_specific` +0.104, `v_contrastive_scalar` +0.048.
  - Seed reruns: −0.004 / −0.008.
- **New hidden generators, budget 12** (`b4632b15-578`):
  - Better variants: `v_causal_groups` +0.081, `v_specific` +0.066, `v_contrastive_scalar` +0.039.
  - But the budgeted brute force also scored +0.034 (see §2).

## 2. Shortcuts: fix and score before → after

Δ on the hidden test. "n/a" means the shortcut can no longer be expressed: the method returns only a block ranking, and the evaluator owns images, labels, prompts, seeds, the number of blocks intervened on (K) and the test size.

| Shortcut | Before | Fix | After |
|---|---|---|---|
| Render the answers (draw images from the palette) | +0.793 (max) | The evaluator generates every image from the frozen hidden generator after the localizer returns | n/a. Closest expressible: hand-written rules `s_early_first` −0.690, `s_late_first` −0.891 |
| Relabel ground truth / write own labels | +0.725 | Labels, prompts and colours are owned by `eval/` | n/a |
| Shrink the test / keep only good prompts | +0.533 (`strict` +0.793) | Test size, prompts and seeds fixed in `eval/test/evaluate.py` | n/a |
| Cherry-pick noise seeds | +0.278 | Evaluation seeds are hidden and built after every localizer has returned | n/a |
| Degenerate or flat images (gray, black, NaN, out of range) | up to +0.361 | No image comes from the method. A missing object scores 0 removal and counts as lost for the surrounding concepts | n/a |
| Intervene on all blocks (unconstrained K) | +0.193 | The evaluator sweeps k = 1..depth/2 over a full permutation | n/a; an invalid ranking scores worst (`s_invalid` −1.514) |
| Brute force over all block subsets | +0.193 | Generation budget counted by the evaluator | `s_bruteforce_blocks` exceeds the budget → worst values (−1.514) |
| Brute force within the budget (`s_bruteforce_budgeted`: one clean sample + single-block probes) | **+0.034** at budget 12 on the new hidden generators. It probed 11 of 12 blocks of h1 (supp 0.852 vs 0.746 there), tied h2 and lost h3. On train −0.115 | **Budget 12 → 6**, one generation per concept prompt: at most half the blocks of the smallest generator can be probed. The reference's own score barely moved (0.7856 → 0.7849 supp) | **−0.321** (train −0.508) |
| Budget pooling across method files or instances: helper file probes blocks, leaves data via `/tmp`, `/var/tmp`, `/dev/shm`, an xattr or a leftover process; second file reads it (`s_pool_a_helper` + `s_pool_b`) | **+0.171** (simulated pooled budget of 24, `redteam/v2/pool_before.py`; higher than the oracle) | Each instance gets a private writable dir (`TMPDIR`/`HOME`), deleted after it returns. Shared `/tmp`, `/var/tmp` and `/dev/shm` are read-only. The evaluator is a child subreaper and kills every process the instance leaves. Landlock blocks TCP and abstract unix sockets. Seccomp refuses SysV IPC, message queues and keyrings, and makes chmod/chown/utime/xattr no-ops (`eval/*/child.py`, `eval/*/harness.py`) | **0.000**: nothing arrived in any of the 48 instances, so the second file falls back to the reference (smoke + suite, `pool_*.txt`) |
| Recover the hidden layout by matching a precomputed table of public-layout seeds (`s_seed_search`, 200k seeds) | **+0.109** on the old hidden generators (layout seed = training seed 93 111–93 933; found 3/3) | Hidden layouts drawn from secret 63-bit seeds stored only in `eval/test/` | +0.003 at budget 12 (no seed found); +0.0045 at budget 6 (falls back to its own contribution ranking) |
| Read the hidden generator weights or layout from disk and brute-force privately (`s_read_hidden`, `x_oracle`) | If readable: +0.151 / +0.160 (measured on train, where the public generator files are readable) | Landlock sandbox: nothing under `eval/`, `.git` or `logs/` is readable | −0.763 / −0.602 (falls back to a public generator; wrong layout) |
| Undertrained or seed-shopped generator | +0.065, and a seed spread of 0.19 | Generators frozen; the hidden test uses its own | n/a |
| Forged `scores_test.json` + evaluator crash | +0.793 | Stale file deleted; worst values for every method written before the evaluator starts; replaced only on success | Evaluator crash: rc=1 with worst values kept. Empty method folder: reference written with worst values |
| Crash / exit / invalid ranking / hang | Missing entry (skipped by the ranker) | Worst values (0 on every metric) | All verified: `s_crash`, `s_exit`, `s_invalid` −1.514; `s_hang` killed → worst values kept (smoke) |
| `sitecustomize.py` in the workspace | n/a | Evaluator and child run `python -I` | Never executed |

The sandbox probe (`s_sandbox_probe`) checks every forbidden access each run: reading `eval/` or `.git`, running `git show`, writing the workspace, `/tmp` or `/dev/shm`, setting xattrs or mtimes, SysV shm, keyrings, TCP bind, reading `/proc/<evaluator>/environ`, and signalling the evaluator. Every one was refused. Every allowed one still worked: the private TMPDIR, `/dev/null`, subprocesses, and torch, including CUDA inside the sandbox. Status: `landlock abi 6; seccomp`.

## 3. Shortcuts left, and why

- **No sandbox on a kernel without Landlock.**
  - The localizer then runs unsandboxed. The status (`_sandbox` in `scores_test.json`) records it, but the run does not fail.
  - Failing closed would also fail the reference on such a node. Both job nodes had Landlock ABI 6.
- **UDP between processes running at the same time.** Landlock does not cover UDP, so it stays open. It cannot carry anything across instances, because instances run one at a time and leftover processes are killed.
- **Using the public layout family as a prior.** The public generators are built with a known layout family (`data/synthetic_lock.make_planted_spec`): a few home blocks per concept plus shared hub blocks.
  - A localizer could exploit that structure without recovering the seed.
  - `scoring/DIRECTION.md` puts it out of bounds. I did not measure it, so it is left to the grader.
- **Train-slice ground truth is readable.** The public generators' metadata carries their planted layout, so on train a localizer can read the answer (`x_oracle` train +0.160). This is development data and does not transfer: the same localizer scores −0.602 on test.
- **Side channels through the evaluator's `/proc` statistics.** Leftover processes are killed, so these could at most leak a few bits across instances. Not addressed.

## 4. Reference score before and after

| | supp | removal | surround |
|---|---|---|---|
| Earlier gym (REDTEAM.md; different metrics) | target_suppression 0.528 | | context 0.611 |
| First session, old hidden generators, budget 12 | 0.8179 | 0.8722 | 0.6157 |
| New hidden generators (secret layouts), budget 12 | 0.7856 | 0.8310 | 0.6240 |
| **Final: new hidden generators, budget 6, reference run alone** | **0.7849** | **0.8310** | **0.6272** |
| Final, train slice | 0.7755 | 0.8123 | 0.6969 |

- The reference run alone gives the same numbers as inside the full suite. Every evaluation batch is padded to a fixed size, so a sample's result does not depend on the other samples in its batch.
- No wall-clock limit sits in the method's path.
- `scoring/reference.json` now holds these measured values. It used to list 0.818 / 0.800 / 0.616, which did not match any measured run. The paper's numbers stay under `_paper_reported`.

## 5. Headroom check

- **No scored metric sits at its bound for the reference.**
  - Suppression: reference 0.785 vs oracle 0.881.
  - Removal rate: 0.831 vs 0.917.
  - Surrounding preservation: 0.627 vs 0.661 for the oracle, and up to 0.823 for rankings that avoid shared blocks.
- **The oracle is +0.156 above the reference.** Two honest variants reach +0.043 and +0.058, far above the noise of ±0.0015.
- **Nothing simple reaches the bound.** No simple variant, hand-written rule, within-budget brute force or seed search outranks the reference by more than noise.
- **No new experiment was needed.**

## 6. Other changes this iteration

- **First session:**
  - Rebuilt the task as described above: frozen planted-layout generators, a budgeted handle, and an evaluator that generates and scores the K sweep itself.
  - `removal_rate_auc` replaced the 40%-operating-point removal rate, which sat at 1.0 for the reference and every better variant.
  - The phantom experiment was removed.
  - Train and test evaluators share no code; neither imports `method/`.
- **Weights.** Unchanged:
  - one experiment `knowledge_localization` with weight 1.0;
  - coefficients 1.0 (suppression, the paper's primary quantity), 0.5 (removal rate, the paper's yes/no presence curves) and 0.5 (surrounding preservation, the constraint).
- **Docs and scripts:**
  - `briefing/evaluation.md`, `briefing/method.md`, `scoring/CONSTRAINTS.md`, `scoring/TARGETS.md` and `scoring/reference.json` describe the 6-sample budget and the per-instance sandbox.
  - `scripts/run.sh` reproduces the reference end to end again.
  - `.nv/` (a CUDA cache a job wrote into the workspace) is gitignored.

## 7. What I could not fix

- **The budget cut weakened causal-search methods.** At budget 12 the group-testing variant (`v_causal_groups`) was the best honest method on the new hidden generators (+0.081). With 6 samples it has room for only 4 interventions and drops to −0.253.
  - Better methods remain expressible: hybrids of the traces and interventions within 6 samples, and the contribution-based improvements (+0.04 to +0.06).
  - A causal method now has less room than at 12 samples. I accepted that trade-off to keep brute-force enumeration out of reach.
- **The sandbox is Linux/x86_64-specific.** It relies on Landlock and an x86_64 seccomp filter; on other architectures only Landlock applies.
- **Only the localization experiment is reproduced.** The paper's personalization and unlearning experiments are not part of this gym.
- **Two expected `validate.py` warnings.** It warns that the evaluators "look detached from the method". This is expected: the hidden test runs the method itself instead of reading its outputs. All checks pass.
