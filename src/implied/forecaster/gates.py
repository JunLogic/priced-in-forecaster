"""Train-v1 G1/G2 machinery: the dev guard, TEST_LOG entries, the GRPO prompt filter, abort rules and gate
statistics. Pure Python and numpy (no torch), so every rule here is unit-tested offline.

See ``docs/build/G1G2_PREREG.md`` (FINAL) for the registered settings these functions implement.

* :func:`guard_split` refuses ``dev`` unless the caller passes ``allow_dev=True`` (the ``--allow-dev`` flag of
  the gate scripts). :func:`check_tasks_in_split` refuses any task outside its split's window.
* :func:`append_dev_invocation` appends a row to ``eval/TEST_LOG.md`` *before* any dev task is loaded.
* :func:`filter_groups` and :func:`filter_report` implement the GRPO prompt filter (reward SD > 1e-12).
* :class:`AbortRules` implements the GRPO abort rules.
* :func:`summarise_gate` computes valid-spec rates and KL improvements with event-clustered bootstrap CIs
  (2,000 draws, seed 0), overall, by stratum and by new vs continuing events.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

from ..data.models import to_ts
from .splits import G3, SPLITS_V1, check_usable

__all__ = ["ZERO_STD", "N_BOOT", "BOOT_SEED", "DevAccessError", "guard_split", "check_tasks_in_split", "refuse_reserved_dev",
           "append_dev_invocation", "DEV_LOG_HEADER", "reward_std", "filter_groups", "filter_report", "AbortRules",
           "cluster_bootstrap", "summarise_gate", "paired_arms", "STRATA", "G1_MIN_VALID", "G1_MARGIN",
           "g1_verdict", "g2_verdict", "ADAPTER_DELTA_MIN", "ADAPTER_DELTA_STEP"]

ZERO_STD = 1e-12  # a group whose reward SD is at or below this carries no GRPO advantage (numerical noise)
N_BOOT = 2000
BOOT_SEED = 0
STRATA = ("ladder", "siblings", "isolated", "hidden-event")
G1_MIN_VALID = 0.95  # D-35: dev valid-spec rate
G1_MARGIN = -0.02  # D-35: non-inferiority margin (nats) for the KL-improvement-vs-heuristic CI lower bound
ADAPTER_DELTA_MIN = 1e-3  # sanity abort: relative L2 change of the adapter from SFT ...
ADAPTER_DELTA_STEP = 50  # ... checked once, after this many GRPO optimizer steps
DEV_LOG_HEADER = "## train-v1 G1/G2 dev execution log"


class DevAccessError(PermissionError):
    """Raised when code would load, score or sample the reserved dev split without explicit permission."""


def guard_split(split: str, allow_dev: bool = False) -> None:
    names = {s.name for s in SPLITS_V1}
    if split not in names:
        raise ValueError(f"unknown split {split!r}; choose from {sorted(names)}")
    if split == "dev" and not allow_dev:
        raise DevAccessError("dev is reserved: scoring it needs --allow-dev, a pushed pre-registration in "
                             "eval/TEST_LOG.md and a logged invocation (one look per gate)")
    check_usable(split, allow_reserved=allow_dev)


_TASK_DATE = re.compile(r":(\d{4}-\d{2}-\d{2}):h")


def refuse_reserved_dev(tasks: Iterable = (), allow_dev: bool = False, task_ids: Iterable[str] = ()) -> None:
    """Refuse tasks (or SFT rows, by task id date) whose as-of or truth time falls in the reserved dev window.

    The G3 December window is refused whatever ``allow_dev`` says (hard-reserved; only forecaster/g3 reads it)."""
    for t in tasks:
        if G3.start_ts <= t.as_of <= G3.end_ts or G3.start_ts <= t.eval_time <= G3.end_ts:
            raise DevAccessError(f"{t.task_id} is in the hard-reserved G3 window {G3.start}..{G3.end}")
    for tid in task_ids:
        m = _TASK_DATE.search(tid or "")
        if m and G3.start_ts <= to_ts(m.group(1)) <= G3.end_ts:
            raise DevAccessError(f"{tid} is in the hard-reserved G3 window {G3.start}..{G3.end}")
    if allow_dev:
        return
    dev = next(s for s in SPLITS_V1 if s.name == "dev")
    for t in tasks:
        if dev.start_ts <= t.as_of <= dev.end_ts or dev.start_ts <= t.eval_time <= dev.end_ts:
            raise DevAccessError(f"{t.task_id} is in the reserved dev window {dev.start}..{dev.end}; "
                                 "pass --allow-dev only under a pushed pre-registration")
    for tid in task_ids:
        m = _TASK_DATE.search(tid or "")
        if m and dev.start_ts <= to_ts(m.group(1)) <= dev.end_ts:
            raise DevAccessError(f"{tid} is in the reserved dev window {dev.start}..{dev.end}")


def check_tasks_in_split(tasks: Iterable, split: str) -> None:
    s = next(x for x in SPLITS_V1 if x.name == split)
    for t in tasks:
        if not (s.start_ts <= t.as_of and t.eval_time <= s.end_ts):
            raise PermissionError(f"{t.task_id} lies outside the {split} split window {s.start}..{s.end}")


def append_dev_invocation(log_path: str, *, commit: str, model: str, adapter: str, prompt_version: str, gate: str,
                          reason: str, tasks_sha256: str, n_tasks: int, when: Optional[datetime] = None) -> str:
    """Append one row to the dev execution log in ``eval/TEST_LOG.md``. Call before loading any dev task."""
    if not reason or len(reason.strip()) < 5:
        raise DevAccessError("a dev invocation needs a --reason")
    when = when or datetime.now(timezone.utc)
    path = Path(log_path)
    text = path.read_text(encoding="utf-8") if path.is_file() else "# Test log\n"
    row = (f"| {when:%Y-%m-%d %H:%M} | {commit} | {gate} | {model} | {adapter} | {prompt_version} | "
           f"{tasks_sha256[:16]} | {n_tasks} | {reason.strip()} |")
    if DEV_LOG_HEADER not in text:  # the execution table is the file's last section, so rows append at the end
        text = text.rstrip("\n") + (f"\n\n{DEV_LOG_HEADER}\n\n| date (UTC) | commit | gate | model | adapter | "
                                    "prompt version | dev tasks SHA-256 (16) | n | reason |\n"
                                    "|---|---|---|---|---|---|---|---|---|")
    elif not text.rstrip("\n").endswith("|"):
        raise DevAccessError(f"{DEV_LOG_HEADER!r} must be the last section of {log_path}")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text.rstrip("\n") + "\n" + row + "\n")
    return row


# ------------------------------------------------------------------ GRPO prompt filter
def reward_std(rewards: Sequence[float]) -> float:
    """Population SD of one group's rewards (the quantity GRPO normalises by)."""
    return float(statistics.pstdev(rewards)) if len(rewards) > 1 else 0.0


def filter_groups(groups: Iterable[dict], threshold: float = ZERO_STD) -> tuple[list[dict], list[dict]]:
    """Split sampled groups into (kept, dropped). Kept groups have reward SD strictly above ``threshold``."""
    kept, dropped = [], []
    for g in groups:
        (kept if reward_std(g["rewards"]) > threshold else dropped).append(g)
    return kept, dropped


def _quantiles(x: Sequence[float]) -> dict:
    if not x:
        return {"n": 0}
    q = np.quantile(np.asarray(x, float), [0.1, 0.25, 0.5, 0.75, 0.9])
    return {"n": len(x), "p10": float(q[0]), "p25": float(q[1]), "median": float(q[2]), "p75": float(q[3]),
            "p90": float(q[4])}


def filter_report(groups: Sequence[dict], threshold: float = ZERO_STD) -> dict:
    """Kept share and reward-SD distribution of survivors, overall and per stratum."""
    out = {}
    by: dict = defaultdict(list)
    for g in groups:
        by["all"].append(g)
        by[g["stratum"]].append(g)
    for key in ["all", *[s for s in STRATA if s in by], *sorted(set(by) - {"all", *STRATA})]:
        gs = by[key]
        kept, _ = filter_groups(gs, threshold)
        sds = [reward_std(g["rewards"]) for g in kept]
        valid = [g.get("valid") for g in gs if g.get("valid") is not None]
        out[key] = {"prompts": len(gs), "kept": len(kept), "kept_share": len(kept) / max(1, len(gs)),
                    "survivor_reward_sd": _quantiles(sds),
                    "valid_rate": (sum(valid) / (8 * len(valid))) if valid else None}
    return out


# ------------------------------------------------------------------ GRPO abort rules
@dataclass
class AbortRules:
    """Abort GRPO when the learning signal or the output format collapses.

    * zero-std: the share of zero-SD groups exceeds ``zero_std_limit`` on ``zero_std_steps`` consecutive
      optimizer steps;
    * valid-spec: the valid-spec rate over the last ``valid_window`` steps falls below ``min_valid`` (checked
      once ``valid_window`` steps have been seen, so one unlucky step of 32 completions cannot abort a run).
    """

    zero_std_limit: float = 0.5
    zero_std_steps: int = 50
    min_valid: float = 0.80
    valid_window: int = 10
    _streak: int = 0
    _valid: deque = field(default_factory=deque, repr=False)

    def update(self, step: int, zero_std_share: float, valid: int, samples: int) -> Optional[str]:
        """Record one optimizer step; return an abort reason or None."""
        self._streak = self._streak + 1 if zero_std_share > self.zero_std_limit else 0
        self._valid.append((valid, samples))
        while len(self._valid) > self.valid_window:
            self._valid.popleft()
        if self._streak >= self.zero_std_steps:
            return (f"step {step}: zero-std share above {self.zero_std_limit} for {self._streak} consecutive "
                    "steps")
        if len(self._valid) == self.valid_window:
            v, n = map(sum, zip(*self._valid))
            if n and v / n < self.min_valid:
                return (f"step {step}: valid-spec rate {v / n:.3f} over the last {self.valid_window} steps is below "
                        f"{self.min_valid}")
        return None

    def state(self) -> dict:
        return {"zero_std_streak": self._streak, "valid_window": list(self._valid)}

    def load_state(self, state: dict) -> None:
        self._streak = int(state.get("zero_std_streak", 0))
        self._valid = deque(tuple(x) for x in state.get("valid_window", []))


# ------------------------------------------------------------------ gate statistics
def cluster_bootstrap(diff: Sequence[float], clusters: Sequence, n_boot: int = N_BOOT, seed: int = BOOT_SEED,
                      level: float = 0.95) -> dict:
    """Mean paired difference with a percentile CI from resampling whole clusters (events).

    Same algorithm and random stream as :func:`implied.app.evaluate.cluster_bootstrap` (tested to match).
    """
    diff = np.asarray(diff, float)
    if len(diff) == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0, "clusters": 0}
    groups: dict = defaultdict(list)
    for i, c in enumerate(clusters):
        groups[c].append(i)
    idx = list(groups.values())
    sums = np.array([diff[g].sum() for g in idx])
    cnts = np.array([len(g) for g in idx])
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(idx), size=(n_boot, len(idx)))
    boot = sums[pick].sum(1) / cnts[pick].sum(1)
    a = (1 - level) / 2
    return {"mean": float(diff.mean()), "lo": float(np.quantile(boot, a)), "hi": float(np.quantile(boot, 1 - a)),
            "n": int(len(diff)), "clusters": int(len(idx))}


def _group_rows(records: Sequence[dict]) -> dict:
    by: dict = defaultdict(list)
    for r in records:
        by["overall"].append(r)
        by[f"stratum:{r['stratum']}"].append(r)
        by[f"cohort:{r['cohort']}"].append(r)
    order = ["overall", *[f"stratum:{s}" for s in STRATA], "cohort:new", "cohort:continuing"]
    return {k: by[k] for k in order + sorted(set(by) - set(order)) if k in by}


def summarise_gate(records: Sequence[dict], n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """Per group: n, events, valid-spec rate, mean KLs and KL improvement (baseline - model) vs heuristic and
    nearest, each with an event-clustered paired bootstrap 95% CI. Positive improvement = the model is better.

    Each record needs ``event, stratum, cohort, valid, kl_model, kl_heuristic, kl_nearest``. Invalid or failing
    specs are scored at the nearest-market loss in ``kl_model`` (registered fallback), and counted as invalid.
    """
    out = {}
    for key, rs in _group_rows(records).items():
        ev = [r["event"] for r in rs]
        km = np.array([r["kl_model"] for r in rs])
        kh = np.array([r["kl_heuristic"] for r in rs])
        kn = np.array([r["kl_nearest"] for r in rs])
        out[key] = {
            "n": len(rs), "events": len(set(ev)), "valid": int(sum(bool(r["valid"]) for r in rs)),
            "valid_rate": float(np.mean([bool(r["valid"]) for r in rs])),
            "families": dict(Counter(r.get("family") or "invalid" for r in rs).most_common()),
            "mean_kl": {"model": float(km.mean()), "heuristic": float(kh.mean()), "nearest": float(kn.mean())},
            "vs_heuristic": cluster_bootstrap(kh - km, ev, n_boot, seed),
            "vs_nearest": cluster_bootstrap(kn - km, ev, n_boot, seed),
        }
    return out


def paired_arms(a: Sequence[dict], b: Sequence[dict], n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """KL improvement of arm ``b`` over arm ``a`` (kl_a - kl_b, positive = b better), task-aligned, by group."""
    by_a = {r["task_id"]: r for r in a}
    if set(by_a) != {r["task_id"] for r in b}:
        raise ValueError("arms must be scored on identical tasks")
    joined = [dict(r, kl_a=by_a[r["task_id"]]["kl_model"]) for r in b]
    out = {}
    for key, rs in _group_rows(joined).items():
        out[key] = cluster_bootstrap([r["kl_a"] - r["kl_model"] for r in rs], [r["event"] for r in rs], n_boot, seed)
    return out


# ------------------------------------------------------------------ gate verdicts (D-35)
def g1_verdict(summary: dict) -> dict:
    """G1 = valid-spec rate >= 95% AND KL improvement vs heuristic CI lower bound > -0.02 (overall)."""
    o = summary["overall"]
    valid_ok = o["valid_rate"] >= G1_MIN_VALID
    lo = o["vs_heuristic"]["lo"]
    kl_ok = lo is not None and lo > G1_MARGIN
    return {"gate": "G1", "valid_rate": o["valid_rate"], "valid_ok": bool(valid_ok), "vs_heuristic_lo": lo,
            "margin": G1_MARGIN, "kl_ok": bool(kl_ok), "pass": bool(valid_ok and kl_ok)}


def g2_verdict(paired: dict) -> dict:
    """G2 = GRPO - SFT KL improvement CI lower bound > 0 (overall). ``paired`` is :func:`paired_arms`(sft, grpo)."""
    lo = paired["overall"]["lo"]
    return {"gate": "G2", "grpo_minus_sft_lo": lo, "pass": bool(lo is not None and lo > 0)}
