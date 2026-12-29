"""Shared constants and helpers for the matrix-completion spike (docs/build/MC_SPIKE.md). DESCRIPTIVE tooling.

Rules this module enforces:
- pm.db is opened read-only by full path and its SHA-256 is checked before and after every script (``check_db``).
- Task files are the registered D-32 files, rebuilt in this worktree by ``scripts/train_v1/build_tasks.py`` and checked
  against the registered SHA-256 (``load_split``). Every task must lie inside its split window.
- Val and dev are refused until the freeze commit recorded in MC_SPIKE.md is an ancestor of HEAD and the frozen files
  are byte-identical to it (``assert_frozen``); each is looked at once (``claim_look``).
- Everything random takes a seed.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist
from typing import Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]

DB_PATH = r"E:\priced-in-pc\priced-in\pm.db"  # main repo copy, opened read-only, never copied or modified
DB_SHA256 = "1add9857231e88d4a045a86ad362a73c11d434c39d2d476ed58e62aea8be8bf5"
TASK_DIR = REPO / "runs" / "tasks" / "train_v1_d32"
TASK_SHA256 = {  # REGISTERED_TASK_SHA256 in scripts/train_v1/g1g2.py (D-32)
    "train": "0056d972058a1585d87f3d5e0219708bab7b82e3509ae5248fd43e8d08fd095f",
    "val": "7d82076fd680f9de6a9eda782f7d50ad2a664779f4de81d6fd75e4850f636d18",
    "dev": "04160cf8d9d6e7bbdab1a5d5a284ba573f82aee2a019c02719b65cc596157993"}
RUNS = REPO / "runs" / "mc"  # git-ignored per-task outputs and caches
EVAL = REPO / "eval" / "mc"  # committed aggregates
DOC = REPO / "docs" / "build" / "MC_SPIKE.md"

STRATA = ("ladder", "siblings", "isolated", "hidden-event")
GROUPS = ("overall", "siblings+hidden-event", "ladder", "siblings", "isolated", "hidden-event")
NAMED_GROUPS = ("overall", "siblings+hidden-event")  # kill rule: groups on which a method may be admitted (D-45)
LEARNED = ("M3", "M3s", "M4", "M4s")
USES_STRATUM_LABEL = {"M0": False, "M1": False, "M2": True, "M2c": True, "M3": False, "M3s": True, "M4": False,
                      "M4s": True}

# Frozen heuristic v1.2 (D-45), constants as given for this spike: logit(q') = lam*logit(q) + (1-lam)*logit(b).
V12_LAMBDA = {"ladder": 0.85, "siblings": 0.50, "isolated": 0.15, "hidden-event": 0.15}
V12_BASE = {"ladder": 0.255, "siblings": 0.249, "isolated": 0.163, "hidden-event": 0.255}
V12_BASE_6DP = {"ladder": 0.254768, "siblings": 0.249139, "isolated": 0.163064, "hidden-event": 0.254601}  # SHRINKAGE.md

EPS = 1e-4  # as reward.kl / executor
K_CONTEXT = 20  # registered context_k of the G1/G2 scorer
N_BOOT, BOOT_SEED = 2000, 0  # gates.cluster_bootstrap (the G1/G2 statistic)
N_BOOT_HOLM = 20000  # tail quantiles for Holm-adjusted bounds (same algorithm, same seed)
FOLD_SEED, N_FOLDS = 0, 5
LAMBDA_GRID = tuple(round(0.05 * i, 2) for i in range(21))
ALPHA = 0.05
BOOT_FACTOR = 1.13  # percentile-bootstrap correction of the formula MDE (G3_POWER_AND_CROSS_EVENT.md 1.3)
Z = NormalDist().inv_cdf

FROZEN_FILES = ("src/spikes/mc/mc_common.py", "src/spikes/mc/panel.py", "src/spikes/mc/build.py",
                "src/spikes/mc/fit.py", "src/spikes/mc/evaluate.py", "eval/mc/frozen.json")


# ----------------------------------------------------------------------------------------------------------- integrity
def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_db() -> str:
    got = sha256_file(DB_PATH)
    if got.lower() != DB_SHA256:
        raise SystemExit(f"{DB_PATH}: SHA-256 {got} != expected {DB_SHA256}")
    return got.upper()


def open_world():
    from implied.data import MarketStore
    from implied.forecaster.world import World

    return World(MarketStore(DB_PATH, readonly=True))  # sqlite URI mode=ro


def load_split(split: str):
    from implied.forecaster.gates import check_tasks_in_split
    from implied.forecaster.tasks import load_tasks

    path = TASK_DIR / f"{split}_masked.jsonl"
    if sha256_file(path) != TASK_SHA256[split]:
        raise SystemExit(f"{path} does not match the registered SHA-256")
    tasks = load_tasks(str(path))
    check_tasks_in_split(tasks, split)
    if any(t.mode != "masked" for t in tasks):
        raise SystemExit("D-32 task files are masked only")
    return tasks


def event_of(task) -> str:
    return task.meta.get("event") or task.target_id


# ------------------------------------------------------------------------------------------------------ freeze / looks
def freeze_commit() -> str | None:
    if not DOC.exists():
        return None
    m = re.search(r"^FREEZE_COMMIT: `([0-9a-f]{40})`", DOC.read_text(encoding="utf-8"), re.M)
    return m.group(1) if m else None


def _git(*args) -> str:
    return subprocess.run(["git", *args], cwd=REPO, check=True, capture_output=True, text=True).stdout


def assert_frozen() -> str:
    """Refuse val/dev unless MC_SPIKE.md records a freeze commit that is an ancestor of HEAD and every frozen file is
    byte-identical to that commit (the kill rule and the frozen configuration were committed before any val task)."""
    c = freeze_commit()
    if c is None:
        raise SystemExit("no FREEZE_COMMIT in docs/build/MC_SPIKE.md: val/dev are refused before the freeze")
    if subprocess.run(["git", "merge-base", "--is-ancestor", c, "HEAD"], cwd=REPO).returncode != 0:
        raise SystemExit(f"freeze commit {c} is not an ancestor of HEAD")
    for f in FROZEN_FILES:
        frozen = subprocess.run(["git", "show", f"{c}:{f}"], cwd=REPO, check=True, capture_output=True).stdout
        if frozen != (REPO / f).read_bytes():
            raise SystemExit(f"{f} differs from the freeze commit {c[:12]}")
    return c


def claim_look(split: str, stage: str) -> Path:
    """One look per split and stage. The marker is written before the split is opened; a second call refuses."""
    EVAL.mkdir(parents=True, exist_ok=True)
    marker = EVAL / f"look_{stage}_{split}.json"
    if marker.exists():
        raise SystemExit(f"{marker.name} exists: {split} was already looked at for {stage} (one look only)")
    if split == "dev" and stage == "evaluate" and not (EVAL / "look_evaluate_val.json").exists():
        raise SystemExit("dev is looked at only after val")
    with open(marker, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"split": split, "stage": stage, "freeze_commit": freeze_commit(), "head": _git("rev-parse", "HEAD").strip()}, f)
        f.write("\n")
    return marker


# --------------------------------------------------------------------------------------------------------------- maths
def clip(p):
    return np.clip(np.asarray(p, float), EPS, 1 - EPS)


def logit(p):
    p = clip(p)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, float)))


def kl_vec(y, p) -> np.ndarray:
    """reward.kl, vectorised: KL(y || p) with p clipped to [EPS, 1 - EPS]."""
    y = np.clip(np.asarray(y, float), 0.0, 1.0)
    p = clip(p)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / p), 0.0)
        b = np.where(y < 1, (1 - y) * np.log(np.where(y < 1, 1 - y, 1) / (1 - p)), 0.0)
    return a + b


def shrink(p, strata: Sequence[str], lam: dict, base: dict) -> np.ndarray:
    """logit(q') = lam_s * logit(q) + (1 - lam_s) * logit(b_s), per task stratum s."""
    lam_v = np.array([lam[s] for s in strata])
    b_v = np.array([base[s] for s in strata])
    return sigmoid(lam_v * logit(p) + (1 - lam_v) * logit(b_v))


def fit_lambda(y, p, strata, base: dict) -> dict:
    """Per stratum, the grid lambda with the lowest mean KL (ties go to the value closest to 1, i.e. unchanged)."""
    y, p, strata = np.asarray(y, float), np.asarray(p, float), np.asarray(strata)
    out = {}
    for s in STRATA:
        m = strata == s
        if not m.any():
            out[s] = 1.0
            continue
        lp, lb = logit(p[m]), logit(base[s])
        best, best_l = math.inf, 1.0
        for lam in sorted(LAMBDA_GRID, reverse=True):
            v = kl_vec(y[m], sigmoid(lam * lp + (1 - lam) * lb)).mean()
            if v < best - 1e-12:
                best, best_l = v, lam
        out[s] = best_l
    return out


def in_group(stratum: str, g: str) -> bool:
    return g == "overall" or stratum == g or (g == "siblings+hidden-event" and stratum in ("siblings", "hidden-event"))


# ----------------------------------------------------------------------------------------------------------- bootstrap
def cluster_draws(diff, clusters, n_boot: int, seed: int = BOOT_SEED) -> np.ndarray:
    """Bootstrap means from resampling whole clusters: the algorithm and random stream of gates.cluster_bootstrap."""
    diff = np.asarray(diff, float)
    groups: dict = defaultdict(list)
    for i, c in enumerate(clusters):
        groups[c].append(i)
    idx = list(groups.values())
    sums = np.array([diff[g].sum() for g in idx])
    cnts = np.array([len(g) for g in idx])
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(idx), size=(n_boot, len(idx)))
    return sums[pick].sum(1) / cnts[pick].sum(1)


def boot_ci(diff, clusters) -> dict:
    from implied.forecaster.gates import cluster_bootstrap

    return cluster_bootstrap(list(diff), list(clusters), N_BOOT, BOOT_SEED)


def holm(comparisons: dict, alpha: float = ALPHA) -> dict:
    """Holm step-down over every comparison, from bootstrap draws (N_BOOT_HOLM, seed 0).

    comparisons: key -> (diff, clusters). The hypothesis is directional (H0: gain <= 0), matching "lower bound of the
    two-sided 95% CI > 0": p = 2 P*(bootstrap mean <= 0) (the one-sided p, doubled to the two-sided scale). The
    comparison ranked k (1-based, by p) is tested at alpha / (m - k + 1): its Holm-adjusted lower bound is the
    alpha / (2 (m - k + 1)) quantile of its draws and it passes iff that bound is > 0. Rejection stops at the first
    failure (step-down). A gain that is clearly negative has p near 1, so it ranks last and cannot block others."""
    m = len(comparisons)
    info = {}
    for key, (d, cl) in comparisons.items():
        dr = cluster_draws(d, cl, N_BOOT_HOLM, BOOT_SEED)
        p = min(1.0, 2 * float((dr <= 0).mean()))
        info[key] = {"p_boot": p, "draws": dr}
    order = sorted(info, key=lambda k: (info[k]["p_boot"], str(k)))
    out, still, run_max = {}, True, 0.0
    for rank, key in enumerate(order, 1):
        level = alpha / (m - rank + 1)
        dr = info[key]["draws"]
        lb = float(np.quantile(dr, level / 2))
        reject = still and lb > 0
        still = still and reject
        run_max = max(run_max, min(1.0, (m - rank + 1) * info[key]["p_boot"]))
        out[key] = {"rank": rank, "m": m, "p_boot": info[key]["p_boot"], "p_holm": run_max, "level": level,
                    "lb_holm": lb, "lb_above_0_after_holm": bool(reject)}
    return out


# ----------------------------------------------------------------------------------------------------------- CV folds
def event_folds(events: Sequence[str], k: int = N_FOLDS, seed: int = FOLD_SEED) -> np.ndarray:
    """Fold id per task: events shuffled with the seed, then assigned largest-first to the fold with fewest tasks."""
    sizes: dict = defaultdict(int)
    for e in events:
        sizes[e] += 1
    evs = sorted(sizes)
    rng = np.random.default_rng(seed)
    rng.shuffle(evs)
    evs = sorted(evs, key=lambda e: -sizes[e])  # stable: ties keep the shuffled order
    load, fold_of = [0] * k, {}
    for e in evs:
        f = int(np.argmin(load))
        fold_of[e] = f
        load[f] += sizes[e]
    return np.array([fold_of[e] for e in events])


# --------------------------------------------------------------------------------------------------------------- power
def rho_boot(diff, clusters) -> dict:
    """G3_POWER_AND_CROSS_EVENT.md 1.1: deff = (clustered / iid CI half-width)^2 = 1 + (m_eff - 1) rho."""
    d = np.asarray(diff, float)
    bc = boot_ci(d, clusters)
    bi = boot_ci(d, list(range(len(d))))
    hw_c, hw_i = (bc["hi"] - bc["lo"]) / 2, (bi["hi"] - bi["lo"]) / 2
    sizes = np.array(list(_sizes(clusters).values()), float)
    m_eff = float((sizes ** 2).sum() / sizes.sum())
    rho = 0.0 if (not hw_i or m_eff <= 1) else max(0.0, ((hw_c / hw_i) ** 2 - 1) / (m_eff - 1))
    return {"n": int(len(d)), "events": int(len(sizes)), "mean_d": float(d.mean()), "sd_d": float(d.std(ddof=1)),
            "share_d_zero": float((np.abs(d) <= 1e-9).mean()), "halfwidth_clustered": hw_c, "halfwidth_iid": hw_i,
            "design_effect": (hw_c / hw_i) ** 2 if hw_i else None, "m_eff": m_eff, "rho_boot": float(rho)}


def _sizes(clusters) -> dict:
    c: dict = defaultdict(int)
    for e in clusters:
        c[e] += 1
    return c


def analytic_mde(sd: float, rho: float, n: int, m_eff: float, alpha: float = ALPHA, power: float = 0.8) -> dict:
    """Half-width = 1.96 sd / sqrt(n) * sqrt(1 + (m_eff - 1) rho); MDE = (z_{1-a/2} + z_power) * half-width / 1.96."""
    hw = 1.96 * sd / math.sqrt(n) * math.sqrt(max(0.0, 1 + (m_eff - 1) * rho))
    mult = Z(1 - alpha / 2) + Z(power)
    mde = mult * hw / 1.96
    return {"halfwidth": hw, "multiplier": mult, "mde": mde, "mde_x1.13": BOOT_FACTOR * mde}


def balanced_m_eff(n: int, events: int) -> float:
    eq = [n // events + (1 if i < n % events else 0) for i in range(events)]
    return sum(s * s for s in eq) / n


def out_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")
