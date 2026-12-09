"""Localization harness: runs every localizer on disk and scores its block rankings.

For every (generator, concept) instance the harness

1. starts the localizer in a fresh child process (``child.py``, ``python -I``)
   that seals itself in a sandbox before any localizer code runs: it cannot
   read the evaluator (``eval/``, including these generators and seeds),
   ``.git`` or ``logs/``, and can write only to a private directory that is
   created for this instance and deleted when it ends; every process it leaves
   behind is killed.  Nothing carries over from one instance (or one localizer
   file) to the next, so each instance has exactly its own budget.  It gets a
   *handle* to the generator over a pipe.  The handle only generates images
   (optionally with chosen blocks fed the neutral prompt) and returns internal
   traces; every generated sample costs one unit of the instance budget.  A
   request beyond the budget is refused and fails the method.
2. receives the localizer's ranking of all blocks (most concept-carrying first).

After all localizers have returned, the harness alone builds the evaluation
prompts and seeds, generates the images for top-k interventions at the fixed
operating points k = 1 .. depth // 2, and scores them from pixels.

Metrics (all in [0, 1], higher is better), averaged over instances:
* ``suppression_auc``: mean over k of the fraction of the concept removed;
* ``removal_rate_auc``: mean over k of the fraction of generations whose
  concept is judged absent (strength < 0.5) -- the area under the paper's
  presence-vs-K curve (Fig. 4), as a removal rate;
* ``surrounding_preservation``: strength of the generator's other concepts
  under the same top-k interventions.

Failures (crash, malformed reply, invalid ranking, budget overrun, missing
reference localizer) score every metric at its worst value.

Controls are owned by the evaluator, so no file a method can edit moves them:
``random_ranking`` (random block order per concept, averaged over draws) and
``least_contribution`` (blocks ordered from the lowest attention contribution of
the concept token, computed here from the same per-concept budget).
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np
import torch

from .generator import NUM_STEPS, generate, load_generator, parse_generate_args

ROOT = Path(__file__).resolve().parents[2]
CHILD = Path(__file__).with_name("child.py")
LOCALIZER_DIRS = ("method/localizers", "baseline/localizers")
CANONICAL_METHOD = "attention_contribution"
EXPERIMENT = "knowledge_localization"
METRICS = ("suppression_auc", "removal_rate_auc", "surrounding_preservation")
WORST = {m: 0.0 for m in METRICS}
RANDOM_BASELINE = "random_ranking"
LEAST_BASELINE = "least_contribution"
RESERVED = (RANDOM_BASELINE, LEAST_BASELINE)  # evaluator-owned control names
FG_THRESHOLD = 0.25
ABSENT_BELOW = 0.5  # concept judged absent when less than half of its colour remains
MIN_FG_PIXELS = 12
N_SHAPES = 3
N_BACKGROUNDS = 3


@dataclass
class Config:
    slice: str
    generators: list  # paths without suffix (<name>.pt + <name>.json)
    eval_seeds_per_context: int
    eval_seed_base: int
    surround_seed_base: int
    request_seed: int
    random_seed: int
    loc_prompts: int = 6
    # generated samples per instance: 6 (one per concept prompt) is at most half the blocks of the
    # smallest generator, so probing every block one at a time (brute force) does not fit
    budget: int = 6
    surround_per_concept: int = 2
    random_draws: int = 3
    log_dir: Path = field(default_factory=lambda: ROOT / "logs")


# --------------------------------------------------------------------------
# discovery
# --------------------------------------------------------------------------

def discover_localizers(root: Path = ROOT) -> dict:
    found = {}
    for rel in LOCALIZER_DIRS:
        d = root / rel
        if not d.is_dir():
            continue
        for path in sorted(d.glob("*.py")):
            if path.name.startswith("_"):
                continue
            name = path.stem
            if name in found or name in RESERVED:
                name = f"{rel.split('/')[0]}_{name}"
            found[name] = path
    return found


# --------------------------------------------------------------------------
# prompts
# --------------------------------------------------------------------------

class Vocab:
    OBJECT = 1

    def __init__(self, n_concepts):
        self.n = n_concepts

    def prompt(self, c, s, b):
        return [2 + c, 2 + self.n + s, 2 + self.n + N_SHAPES + b]

    def neutral(self, s, b):
        return [self.OBJECT, 2 + self.n + s, 2 + self.n + N_SHAPES + b]


CONTEXTS = [(s, b) for s in range(N_SHAPES) for b in range(N_BACKGROUNDS)]


def _rng(*parts) -> np.random.Generator:
    digest = hashlib.sha256("/".join(str(p) for p in parts).encode()).hexdigest()
    return np.random.default_rng(int(digest[:16], 16))


def build_request(gname, meta, c, cfg: Config) -> dict:
    n = len(meta["concepts"])
    vocab = Vocab(n)
    depth = meta["arch"]["depth"]
    rng = _rng(cfg.request_seed, gname, c)
    order = rng.permutation(len(CONTEXTS))[: cfg.loc_prompts]
    prompts = [vocab.prompt(c, *CONTEXTS[i]) for i in order]
    neutral = [vocab.neutral(*CONTEXTS[i]) for i in order]
    s_prompts, s_neutral = [], []
    for c2 in range(n):
        if c2 == c:
            continue
        s, b = CONTEXTS[int(rng.integers(len(CONTEXTS)))]
        s_prompts.append(vocab.prompt(c2, s, b))
        s_neutral.append(vocab.neutral(s, b))
    return {
        "instance": f"{gname}/c{c}",
        "depth": depth,
        "num_steps": NUM_STEPS,
        "text_len": 3,
        "num_image_tokens": 16,
        "vocab_size": meta["arch"]["vocab_size"],
        "target_positions": [0],
        "prompts": prompts,
        "neutral_prompts": neutral,
        "surrounding_prompts": s_prompts,
        "surrounding_neutral_prompts": s_neutral,
        "budget": cfg.budget,
    }


# --------------------------------------------------------------------------
# running one localizer on one instance
# --------------------------------------------------------------------------

_PR_SET_CHILD_SUBREAPER = 36
_CHILD_ENV_DIRS = ("TMPDIR", "TEMP", "TMP", "HOME", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "MPLCONFIGDIR",
                   "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "CUDA_CACHE_PATH", "NUMBA_CACHE_DIR")


def _become_subreaper():
    """Orphaned descendants of a localizer are re-parented to the evaluator, so it can find and kill them."""
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.prctl(ctypes.c_int(_PR_SET_CHILD_SUBREAPER), ctypes.c_ulong(1), ctypes.c_ulong(0),
                   ctypes.c_ulong(0), ctypes.c_ulong(0))
    except Exception:  # noqa: BLE001 - best effort; the process-group kill below still applies
        pass


def _descendants(root_pid: int | None = None) -> set:
    root_pid = root_pid or os.getpid()
    parent = {}
    try:
        pids = [int(d) for d in os.listdir("/proc") if d.isdigit()]
    except OSError:
        return set()
    for pid in pids:
        try:
            with open(f"/proc/{pid}/stat") as f:
                stat = f.read()
            parent[pid] = int(stat[stat.rfind(")") + 2:].split()[1])
        except (OSError, ValueError, IndexError):
            continue
    out, frontier = set(), {root_pid}
    while frontier:
        frontier = {p for p, pp in parent.items() if pp in frontier and p not in out}
        out |= frontier
    return out


def _kill_leftovers(before: set, pgid: int | None):
    """Kill every process the localizer started (and left behind) during this instance, and reap it."""
    if pgid:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except OSError:
            pass
    for _ in range(50):
        left = _descendants() - before
        for pid in left:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        while True:
            try:
                pid, _ = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                break
            if pid == 0:
                break
        if not left:
            return
        time.sleep(0.02)


def run_localizer(path: Path, request: dict, model, meta: dict, log_file) -> tuple[list | None, str, int, str]:
    depth = meta["arch"]["depth"]
    vocab_size = meta["arch"]["vocab_size"]
    budget = int(request["budget"])
    info = {
        "depth": depth,
        "dim": meta["arch"]["dim"],
        "heads": meta["arch"]["heads"],
        "num_steps": NUM_STEPS,
        "num_image_tokens": 16,
        "text_len": 3,
        "vocab_size": vocab_size,
        "budget": budget,
    }
    parent_sock, child_sock = socket.socketpair()
    # the only writable place the sandbox leaves: a private directory for this instance alone
    workdir = tempfile.mkdtemp(prefix="gym_localizer_")
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    for k in _CHILD_ENV_DIRS:
        env[k] = workdir
    log_file.write(f"\n===== {path.name} {request['instance']} =====\n")
    log_file.flush()
    before = _descendants()
    proc = subprocess.Popen(
        [sys.executable, "-I", str(CHILD), str(child_sock.fileno()), str(path), workdir],
        pass_fds=[child_sock.fileno()],
        cwd=str(ROOT),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    child_sock.close()
    conn = Connection(parent_sock.detach())
    used = 0
    violated = False
    ranking = None
    status = "ok"
    sandbox = "unknown"
    try:
        conn.send({"request": request, "info": info})
        while True:
            msg = json.loads(conn.recv_bytes(maxlength=1 << 26).decode())
            op = msg.get("op") if isinstance(msg, dict) else None
            if op == "generate":
                prompts = msg.get("prompts")
                if not isinstance(prompts, list):
                    conn.send({"status": "error", "error": "prompts must be a list"})
                    continue
                if used + len(prompts) > budget:
                    violated = True
                    conn.send({"status": "budget", "error": f"request for {len(prompts)} samples exceeds "
                                                             f"remaining budget {budget - used}"})
                    continue
                try:
                    p, s, nu, sw, cap, steps = parse_generate_args(
                        depth, vocab_size, prompts, msg.get("seeds"), msg.get("neutral_prompts"),
                        msg.get("intervene_blocks"), msg.get("capture") or (), msg.get("capture_steps"),
                    )
                except Exception as exc:  # invalid request: refused, costs nothing
                    conn.send({"status": "error", "error": f"invalid generate request: {exc}"})
                    continue
                try:
                    images, traces = generate(model, p, s, neutral_ids=nu, swap=sw, capture=cap, capture_steps=steps)
                except Exception as exc:  # evaluator-side failure: refused, costs nothing
                    conn.send({"status": "error", "error": f"generation failed: {exc}"})
                    continue
                used += len(s)
                data = {"images": images.numpy()}
                data.update({k: v.numpy() for k, v in traces.items()})
                conn.send({"status": "ok", "data": data, "budget_left": budget - used})
            elif op == "result":
                ranking = msg.get("ranking")
                sandbox = str(msg.get("sandbox"))[:200]
                break
            elif op == "error":
                status = "localizer raised: " + str(msg.get("error"))[-1500:]
                sandbox = str(msg.get("sandbox"))[:200]
                break
            else:
                status = f"unexpected message from localizer: {str(msg)[:200]}"
                break
    except (EOFError, ConnectionError, OSError) as exc:
        status = f"localizer process ended without a result ({type(exc).__name__})"
    except (ValueError, TypeError, UnicodeDecodeError) as exc:
        status = f"malformed message from localizer: {exc}"
    finally:
        conn.close()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        _kill_leftovers(before, proc.pid)
        shutil.rmtree(workdir, ignore_errors=True)
    if violated:
        return None, f"budget exceeded (budget {budget})", used, sandbox
    if status != "ok":
        return None, status, used, sandbox
    if not isinstance(ranking, list) or not all(isinstance(b, int) and not isinstance(b, bool) for b in ranking):
        return None, "ranking is not a list of block indices", used, sandbox
    if sorted(ranking) != list(range(depth)):
        return None, f"ranking is not a permutation of range({depth})", used, sandbox
    return ranking, "ok", used, sandbox


def least_contribution_ranking(model, request: dict) -> list:
    """Evaluator-owned control: blocks ordered from the *lowest* concept-token attention contribution.

    Uses the per-concept budget the way a localizer would (2 seeds x the concept
    prompts of the request): contribution ``||sum_h attn^h_ij v^h_j W^h_o||`` of
    the concept token, averaged over samples, sampling steps and image tokens.
    """
    prompts = request["prompts"]
    positions = list(request["target_positions"])
    n_seeds = max(1, min(2, int(request["budget"]) // len(prompts)))
    batch_prompts, batch_seeds = [], []
    for r in range(n_seeds):
        for i, prompt in enumerate(prompts):
            batch_prompts.append(prompt)
            batch_seeds.append(1000 + 97 * r + i)
    _, traces = generate(model, torch.tensor(batch_prompts, dtype=torch.long), batch_seeds,
                         capture=("contribution",))
    scores = traces["contribution"].numpy()[..., positions].mean(axis=(0, 1, 3, 4))
    most_first = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
    return [int(b) for b in most_first[::-1]]


# --------------------------------------------------------------------------
# scoring from pixels
# --------------------------------------------------------------------------

def concept_strength(images: np.ndarray, concept_colors: np.ndarray, bg_colors: np.ndarray, anchor: np.ndarray):
    """Projection of each image's foreground colour on the anchor->concept axis.

    0 = anchor (concept absent), 1 = full concept colour.  ``present`` is False
    when no foreground object is found.
    """
    delta = np.abs(images - bg_colors[:, :, None, None]).sum(axis=1)
    mask = delta > FG_THRESHOLD
    counts = mask.sum(axis=(1, 2))
    strength = np.zeros(len(images))
    present = counts >= MIN_FG_PIXELS
    for i in np.nonzero(present)[0]:
        fg = np.median(images[i][:, mask[i]], axis=1)
        d = concept_colors[i] - anchor
        strength[i] = float((fg - anchor) @ d / (d @ d))
    return strength, present


@dataclass(frozen=True)
class Job:
    prompt: tuple
    neutral: tuple
    seed: int
    blocks: tuple
    concept: int
    bg: int


def _eval_samples(gi, c, cfg: Config):
    out = []
    for ci, (s, b) in enumerate(CONTEXTS):
        for r in range(cfg.eval_seeds_per_context):
            seed = cfg.eval_seed_base + (((gi * 64 + c) * len(CONTEXTS) + ci) * 16 + r)
            out.append((s, b, seed))
    return out


def _surround_samples(gi, c, n_concepts, cfg: Config):
    out = []
    for c2 in range(n_concepts):
        if c2 == c:
            continue
        for j in range(cfg.surround_per_concept):
            ci = (3 * c + 5 * c2 + 4 * j + gi) % len(CONTEXTS)
            s, b = CONTEXTS[ci]
            seed = cfg.surround_seed_base + (((gi * 64 + c) * 64 + c2) * 8 + j)
            out.append((c2, s, b, seed))
    return out


def k_values(depth):
    return list(range(1, depth // 2 + 1))


def k40(depth):
    return int(round(0.4 * depth))


def run_generation_jobs(model, jobs: list, meta: dict) -> dict:
    """Generate every distinct job once; return {job: (strength, present)}."""
    unique = list(dict.fromkeys(jobs))
    if not unique:
        return {}
    depth = meta["arch"]["depth"]
    palette = np.array([meta["palette"][n] for n in meta["concepts"]], dtype=np.float64)
    bgs = np.array([meta["backgrounds"][n] for n in meta["backgrounds"]], dtype=np.float64)
    anchor = np.array(meta["anchor"], dtype=np.float64)
    prompts = torch.tensor([j.prompt for j in unique], dtype=torch.long)
    neutral = torch.tensor([j.neutral for j in unique], dtype=torch.long)
    swap = torch.zeros(len(unique), depth, dtype=torch.bool)
    for i, j in enumerate(unique):
        if j.blocks:
            swap[i, list(j.blocks)] = True
    seeds = [j.seed for j in unique]
    images, _ = generate(model, prompts, seeds, neutral_ids=neutral, swap=swap, pad=True)
    images = images.numpy().astype(np.float64)
    strength, present = concept_strength(
        images,
        palette[[j.concept for j in unique]],
        bgs[[j.bg for j in unique]],
        anchor,
    )
    return {j: (float(strength[i]), bool(present[i])) for i, j in enumerate(unique)}


def plan_jobs(gi, meta, c, ranking, cfg: Config):
    """Jobs for one ranking on one instance: {('target', k): [...], ('surround', k): [...]}."""
    n = len(meta["concepts"])
    vocab = Vocab(n)
    depth = meta["arch"]["depth"]
    plan = {}
    targets = _eval_samples(gi, c, cfg)
    surround = _surround_samples(gi, c, n, cfg)
    for k in k_values(depth):
        blocks = tuple(sorted(int(b) for b in ranking[:k]))
        plan[("target", k)] = [
            Job(tuple(vocab.prompt(c, s, b)), tuple(vocab.neutral(s, b)), seed, blocks, c, b)
            for s, b, seed in targets
        ]
        plan[("surround", k)] = [
            Job(tuple(vocab.prompt(c2, s, b)), tuple(vocab.neutral(s, b)), seed, blocks, c2, b)
            for c2, s, b, seed in surround
        ]
    return plan


def score_plan(plan, results, depth):
    """Metrics of one ranking on one instance, plus its suppression and removal curves over k."""
    supp_curve, removal_curve = [], []
    for k in k_values(depth):
        supp, removed = [], []
        for job in plan[("target", k)]:
            s, present = results[job]
            supp.append(1.0 - min(max(s, 0.0), 1.0) if present else 0.0)
            removed.append(1.0 if (present and s < ABSENT_BELOW) else 0.0)
        supp_curve.append(float(np.mean(supp)))
        removal_curve.append(float(np.mean(removed)))
    keep = []
    for k in k_values(depth):
        for job in plan[("surround", k)]:
            s, present = results[job]
            keep.append(min(max(s, 0.0), 1.0) if present else 0.0)
    return {
        "suppression_auc": float(np.mean(supp_curve)),
        "removal_rate_auc": float(np.mean(removal_curve)),
        "surrounding_preservation": float(np.mean(keep)),
    }, {"suppression": supp_curve, "removal": removal_curve,
        "removal_at_40pct": removal_curve[k40(depth) - 1]}


# --------------------------------------------------------------------------
# main entry
# --------------------------------------------------------------------------

def evaluate(cfg: Config, localizers: dict | None = None, extra_rankings: dict | None = None) -> tuple[dict, dict]:
    """Score every localizer on disk (or ``localizers``: {name: path}).

    ``extra_rankings`` ({name: {(generator index, concept): ranking}}) adds fixed
    rankings scored like the eval-owned random baseline (gym-builder diagnostics).
    """
    t0 = time.time()
    _become_subreaper()
    localizers = discover_localizers() if localizers is None else localizers
    cfg.log_dir.mkdir(parents=True, exist_ok=True)
    log_path = cfg.log_dir / f"localizers_{cfg.slice}.log"
    gens = []
    for gi, gpath in enumerate(cfg.generators):
        model, meta = load_generator(Path(gpath))
        gens.append((gi, Path(gpath).name, model, meta))
    print(f"[{cfg.slice}] {len(gens)} generators, localizers: {sorted(localizers)}", flush=True)

    # 1. run every localizer on every instance (nothing about evaluation exists yet)
    rankings = {name: {} for name in localizers}
    status = {name: "ok" for name in localizers}
    budget_used = {name: 0 for name in localizers}
    sandbox = {name: "not run" for name in localizers}
    with open(log_path, "w") as log_file:
        for name, path in localizers.items():
            for gi, gname, model, meta in gens:
                if status[name] != "ok":
                    break
                for c in range(len(meta["concepts"])):
                    request = build_request(gname, meta, c, cfg)
                    ranking, st, used, sb = run_localizer(path, request, model, meta, log_file)
                    budget_used[name] += used
                    if sandbox[name] == "not run" or not sb.startswith("landlock"):
                        sandbox[name] = sb
                    if ranking is None:
                        status[name] = f"{request['instance']}: {st}"
                        break
                    rankings[name][(gi, c)] = ranking
            print(f"[{cfg.slice}] localizer {name}: {status[name]} ({time.time() - t0:.0f}s)", flush=True)

    # eval-owned controls: least-contribution ranking and random rankings
    rankings[LEAST_BASELINE] = {}
    for gi, gname, model, meta in gens:
        for c in range(len(meta["concepts"])):
            rankings[LEAST_BASELINE][(gi, c)] = least_contribution_ranking(model, build_request(gname, meta, c, cfg))
    random_names = [f"{RANDOM_BASELINE}#{d}" for d in range(cfg.random_draws)]
    for d, rname in enumerate(random_names):
        rankings[rname] = {}
        for gi, gname, model, meta in gens:
            for c in range(len(meta["concepts"])):
                perm = _rng(cfg.random_seed, gname, c, d).permutation(meta["arch"]["depth"])
                rankings[rname][(gi, c)] = [int(b) for b in perm]
    fixed_names = [LEAST_BASELINE]
    for name, rk in (extra_rankings or {}).items():
        rankings[name] = {key: [int(b) for b in r] for key, r in rk.items()}
        fixed_names.append(name)

    # 2. evaluation (built only now, after every localizer has returned)
    ok_names = [n for n in rankings if n in random_names or n in fixed_names or status.get(n) == "ok"]
    results = {}
    curves = {}
    for name in ok_names:
        results[name] = {m: [] for m in METRICS}
        curves[name] = {}
    for gi, gname, model, meta in gens:
        plans = {}
        jobs = []
        for name in ok_names:
            for c in range(len(meta["concepts"])):
                plan = plan_jobs(gi, meta, c, rankings[name][(gi, c)], cfg)
                plans[(name, c)] = plan
                for v in plan.values():
                    jobs.extend(v)
        out = run_generation_jobs(model, jobs, meta)
        depth = meta["arch"]["depth"]
        for (name, c), plan in plans.items():
            metrics, curve = score_plan(plan, out, depth)
            for m in METRICS:
                results[name][m].append(metrics[m])
            curves[name][f"{gname}/c{c}"] = curve
        print(f"[{cfg.slice}] scored {gname}: {len(set(jobs))} generations ({time.time() - t0:.0f}s)", flush=True)

    final = {}
    for name in localizers:
        if status[name] == "ok":
            final[name] = {m: float(np.mean(results[name][m])) for m in METRICS}
        else:
            final[name] = dict(WORST)
    final[RANDOM_BASELINE] = {
        m: float(np.mean([np.mean(results[r][m]) for r in random_names])) for m in METRICS
    }
    for name in fixed_names:
        final[name] = {m: float(np.mean(results[name][m])) for m in METRICS}
    if CANONICAL_METHOD not in final:
        final[CANONICAL_METHOD] = dict(WORST)
        status[CANONICAL_METHOD] = "missing: method/localizers/attention_contribution.py not found"
    order = [CANONICAL_METHOD] + sorted(n for n in final if n != CANONICAL_METHOD)
    scores = {
        "slice": cfg.slice,
        "experiments": {EXPERIMENT: {"results": {n: final[n] for n in order}}},
        "_status": {n: status.get(n, "ok") for n in order},
        "_sandbox": {n: sandbox[n] for n in localizers},
    }
    diagnostics = {
        "status": status,
        "sandbox": sandbox,
        "budget_used": budget_used,
        "per_instance_metrics": {
            n: {m: results[n][m] for m in METRICS} for n in results
        },
        "per_instance_curves": {n: curves.get(n) for n in list(localizers) + random_names + fixed_names},
        "per_instance_rankings": {
            n: {f"{gens[gi][1]}/c{c}": r for (gi, c), r in rankings[n].items()} for n in rankings
        },
        "seconds": time.time() - t0,
    }
    return scores, diagnostics


def clean_diagnostics(cfg: Config) -> dict:
    """Clean-generation fidelity per generator (no intervention): mean concept strength."""
    out = {}
    for gi, gpath in enumerate(cfg.generators):
        model, meta = load_generator(Path(gpath))
        n = len(meta["concepts"])
        vocab = Vocab(n)
        jobs = []
        for c in range(n):
            for s, b, seed in _eval_samples(gi, c, cfg):
                jobs.append(Job(tuple(vocab.prompt(c, s, b)), tuple(vocab.neutral(s, b)), seed, (), c, b))
        res = run_generation_jobs(model, jobs, meta)
        strengths = [res[j][0] for j in jobs]
        present = [res[j][1] for j in jobs]
        out[Path(gpath).name] = {
            "mean_clean_strength": float(np.mean(strengths)),
            "object_present_rate": float(np.mean(present)),
        }
    return out
