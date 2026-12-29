"""The ladder of the plan's section 9: which configurations exist, where their files are, and the gates between them.

A gate reads only the ledger of looks and the files of finished runs, so a queue that works through the night decides by
the plan's rules and by nothing else. Scores compared by a gate are Brier scores of the official tuning rows, as made (no
calibration fitted on tuning rows on either side).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from . import looks as L

__all__ = ["RUNS", "Untrained", "UNTRAINED", "TRAINED", "Store", "Gate", "resolve_training", "best_so_far", "gate_seeds", "gate_g1",
           "gate_g2", "leak_check", "rung7_members"]

RUNS = Path(r"E:\priced-in-pc\model_data\runs")


@dataclass(frozen=True)
class Untrained:
    size: str  # "4b" | "1.7b" | "qwen3:8b" (ollama)
    readout: str  # "direct" | "reasoned"
    field: str
    calibrate: bool  # also forecasts training rows, for the two-number calibration of rung 3


# Amendment 4: everything runs on the build without headlines, except the headline arm (HU, HT).
UNTRAINED = {"U1": Untrained("4b", "direct", "prompt_plain", False), "U2": Untrained("4b", "direct", "prompt", True),
             "U3": Untrained("4b", "reasoned", "prompt", True), "U4": Untrained("1.7b", "direct", "prompt", True),
             "U5": Untrained("qwen3:8b", "reasoned", "prompt", True),
             # the reference that the gate of G2 needs ("its own untrained 1.7B"); not a rung of its own
             "U7": Untrained("1.7b", "reasoned", "prompt", False)}

# size, anchor, target, learning rate; None = decided by a gate when the run starts
TRAINED = {"T1": ("1.7b", "none", "outcome", 1e-4), "T2": ("1.7b", "baseline", "outcome", 1e-4),
           "T3": ("4b", "none", "outcome", 1e-4), "T4": ("4b", "baseline", "outcome", 1e-4),
           "T5": ("4b", None, "outcome", 3e-5), "T6": ("4b", None, "mixed", None),
           "TX": ("1.7b", None, "shuffled", 1e-4)}

HEADLINE = ("HU", "HT", "HT-s1", "HT-s2")

# Who may use the looks, most important first (amendment 4). A later one runs only if the open ones before it still fit.
LOOKS = (("rung1", ("B0", "B1", "B2", "B3", "B4")), ("U1", ("U1",)), ("U2", ("U2",)), ("U3", ("U3",)), ("U4", ("U4",)), ("U5", ("U5",)),
         ("rung3", ("C2", "C3", "C4", "C5", "S")), ("T1", ("T1",)), ("T2", ("T2",)), ("T3", ("T3",)), ("T4", ("T4",)), ("TX", ("TX",)),
         ("best-s1", ("s1",)), ("best-s2", ("s2",)), ("G1", ("G1",)), ("HU", ("HU",)), ("HT", ("HT",)), ("HT-s1", ("HT-s1",)),
         ("HT-s2", ("HT-s2",)), ("A", ("A",)), ("T5", ("T5",)), ("T6", ("T6",)), ("U7", ("U7",)), ("G2", ("G2",)),
         ("G2-s1", ("G2-s1",)), ("G2-s2", ("G2-s2",)))


class Gate(Exception):
    """The plan says that this run does not happen. Not an error: the job ends as skipped."""


class Store:
    """The results of one dataset version: scores from the ledger, forecasts and settings from the run folders."""

    def __init__(self, version: str, runs=RUNS, ledger=L.LEDGER):
        self.version, self.dir, self.ledger = version, Path(runs) / version, Path(ledger)

    def folder(self, config: str) -> Path:
        return self.dir / config

    def lines(self) -> dict:
        """{configuration: its last line} for this dataset version."""
        return {x["config"]: x for x in L.read(self.ledger) if x["dataset"] == self.version}

    def brier(self, config: str) -> Optional[float]:
        x = self.lines().get(config)
        return None if x is None else x["official"]["brier"]

    def need(self, *configs) -> dict:
        got = {c: self.brier(c) for c in configs}
        missing = [c for c, v in got.items() if v is None]
        if missing:
            raise Gate(f"needs a score of {', '.join(missing)}, and there is none (failed, stopped itself or not run)")
        return got

    def forecasts(self, config: str) -> dict:
        """{row_id: p} on the tuning rows, exactly as scored."""
        return json.loads((self.folder(config) / "tune_forecasts.json").read_text(encoding="utf-8"))

    def baseline(self) -> dict:
        """{"name", "train": out-of-fold {row_id: p}, "tune": {row_id: p}}: the best of B0 to B4 on tuning."""
        path = self.dir / "baseline.json"
        if not path.exists():
            raise Gate("rung 1 has not chosen the baseline yet")
        return json.loads(path.read_text(encoding="utf-8"))

    def settings(self, config: str) -> dict:
        return json.loads((self.folder(config) / "train.json").read_text(encoding="utf-8"))["config"]

    def check_budget(self, job: str) -> None:
        """Amendment 4: the looks still needed by more important runs are kept free for them."""
        used, reserved = len(L.read(self.ledger)), 0
        for name, looks in LOOKS:
            done = self.dir / name / "done.json"
            over = done.exists()  # scored, skipped by a gate, or stopped by itself
            if name == job:
                if not over and used + reserved + len(looks) > L.LIMIT:
                    raise Gate(f"{used} of {L.LIMIT} looks are used and {reserved} are reserved for more important runs")
                return
            reserved += 0 if over else len(looks)
        raise ValueError(f"{job} is not in the list of looks")

    def check_leak_stop(self) -> None:
        if (self.dir / "STOP_LEAK.json").exists():
            raise Gate("the control run improved on tuning (STOP_LEAK.json): something is leaking and everything stops (plan, section 9)")


def _better(scores: dict) -> str:
    return min(scores, key=lambda c: (scores[c], c))


def best_so_far(store: Store, names) -> str:
    got = {n: store.brier(n) for n in names}
    got = {n: v for n, v in got.items() if v is not None}
    if not got:
        raise Gate(f"none of {', '.join(names)} has a score")
    return _better(got)


def resolve_training(name: str, store: Store) -> dict:
    """The settings of a run of rung 4, with "better of ..." and "best so far" filled in from the ledger."""
    size, anchor, target, lr = TRAINED[name]
    why = "fixed by the plan"
    if name == "TX":
        src = _better(store.need("T1", "T2"))
        anchor, why = TRAINED[src][1], f"starts like {src}, the better of T1 and T2"
    elif name == "T5":
        src = _better(store.need("T3", "T4"))
        anchor, why = TRAINED[src][1], f"starts like {src}, the better of T3 and T4"
    elif name == "T6":
        src = best_so_far(store, ("T3", "T4", "T5"))
        s = store.settings(src)
        anchor, lr, why = s["anchor"], s["lr"], f"like {src}, the best 4B run so far"
    return {"size": size, "anchor": anchor, "target": target, "field": "prompt", "lr": lr, "why": why}


RUNG1_TO_3 = ("B0", "B1", "B2", "B3", "B4", "U1", "U2", "U3", "U4", "U5", "C2", "C3", "C4", "C5", "S")
RUNG4 = ("T1", "T2", "T3", "T4", "T5", "T6")


def gate_seeds(store: Store, candidates=RUNG4) -> str:
    """Rung 4: seeds 1 and 2 for the best run, if it beats everything in rungs 1 to 3."""
    best = best_so_far(store, candidates)
    other = best_so_far(store, RUNG1_TO_3)
    a, b = store.brier(best), store.brier(other)
    if not a < b:
        raise Gate(f"the best training run, {best} ({a:.4f}), does not beat {other} ({b:.4f})")
    return best


def gate_headline_seeds(store: Store) -> str:
    """The headline version gets its seeds, and so can become the candidate, if it beats everything scored before it."""
    a = store.need("HT")["HT"]
    other = best_so_far(store, RUNG1_TO_3 + RUNG4 + ("HU",))
    if not a < store.brier(other):
        raise Gate(f"HT ({a:.4f}) does not beat {other} ({store.brier(other):.4f})")
    return "HT"


def gate_g1(store: Store) -> str:
    x = store.lines().get("U3")
    if x is None:
        raise Gate("U3 has no score")
    if x["official"]["auc"] < 0.60:
        raise Gate(f"U3 ranks the tuning questions with an AUC of {x['official']['auc']:.3f}; G1 needs 0.60")
    return f"U3 has an AUC of {x['official']['auc']:.3f}"


def gate_g2(store: Store) -> str:
    s = store.need("G1", "U7")
    if s["U7"] - s["G1"] < 0.005:
        raise Gate(f"G1 ({s['G1']:.4f}) is less than 0.005 better than its untrained model ({s['U7']:.4f})")
    return f"G1 improved from {s['U7']:.4f} to {s['G1']:.4f}"


LEAK_MARGIN = 0.005


def leak_check(tx: dict, start: dict, paired: dict) -> dict:
    """The verdict on the control (amendment 4, fixed before any run). TX is compared with its own starting point: the baseline,
    or the constant YES rate of the training rows if it starts from nothing. Everything stops if TX is at least 0.005 better
    or if the whole 95% interval is below 0. A smaller dip is reported to the lead."""
    return {"tx_brier": tx["official"]["brier"], "start_brier": start["brier"], "start": start["name"], "paired": paired,
            "lower_average": paired["diff"] < 0, "stop": paired["hi"] < 0 or paired["diff"] <= -LEAK_MARGIN}


def rung7_members(store: Store) -> list:
    """The three best different configurations (a second seed of a run is not a different one)."""
    s = {c: x["official"]["brier"] for c, x in store.lines().items() if "-s" not in c and c not in ("TX", "A", "U7", "HU")}
    base = store.baseline()["name"]
    s = {c: v for c, v in s.items() if not c.startswith("B") or c == base}
    if len(s) < 3:
        raise Gate("fewer than three configurations have a score")
    return sorted(s, key=lambda c: (s[c], c))[:3]


def log_odds_mean(members: list, store: Store) -> dict:
    from .scoring import logit, sigmoid

    f = [store.forecasts(c) for c in members]
    ids = sorted(set.intersection(*(set(x) for x in f)))
    return {i: float(sigmoid(np.mean([logit(x[i]) for x in f]))) for i in ids}
