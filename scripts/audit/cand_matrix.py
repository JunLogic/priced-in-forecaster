"""Candidate matrix over the per-task table (runs/audit/cands_train.jsonl). Pure numpy: no world, no db.

Candidate set (Q4), per task, each RAW and again with the frozen v1.2 per-stratum shrink applied (``|s``):
  v1.1           the heuristic's own spec (ladder / partition / copy-nearest; falls back to nearest on failure)
  nearest        copy of the highest-TF-IDF-similarity context market
  base           the stratum base-rate constant b_s (identical raw and shrunk, so it appears once)
  copy:<id>      EVERY single-market copy over the visible k=20 context (non-complement)
  ladder:{all,top2,top1}:{constant,damped,flat}   when the context has same-event, same-template rungs that form a
                 date/threshold ladder: all rungs / the 2 / the 1 most similar rungs, x 3 extrapolations (executor)
  partition:{complete,rs0.25,rs0.5,rs0.75}        when same-event markets are visible: p = 1 - sum(same-event prices)
                 (complete) or a residual share of that leftover (executor); NOT gated on sum <= 1.05
v1.2 = v1.1|s (reproduces the spike's M2 exactly).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from audit_common import RUNS, V12_BASE, V12_LAMBDA, kl_vec, shrink

# menu used by the realistic selector (rank-based, so a class means the same thing in every task)
COPY_MENU = ("rank1", "rank2", "rank3", "se_top", "sib_maxp")
LADDER_MENU = ("ladder:all:constant", "ladder:all:damped", "ladder:all:flat", "ladder:top2:damped", "ladder:top1:damped")
PART_MENU = ("partition:complete", "partition:rs0.25", "partition:rs0.5", "partition:rs0.75")


def load_rows(path=None):
    return [json.loads(x) for x in open(path or RUNS / "cands_train.jsonl", encoding="utf-8")]


def menu_raw(r: dict) -> dict:
    """Raw predictions of the rank-based menu for one task (missing item = absent)."""
    ctx = sorted(r["ctx"], key=lambda c: -c["sim"])
    out = {"v1.1": r["p_m1"], "base": None}
    for k, nm in enumerate(("rank1", "rank2", "rank3")):
        if len(ctx) > k:
            out[nm] = ctx[k]["p"]
    se = [c for c in ctx if c["same_event"]]
    if se:
        out["se_top"] = se[0]["p"]
        out["sib_maxp"] = max(c["p"] for c in se)
    for k in LADDER_MENU + PART_MENU:
        if k in r["spec_cands"]:
            out[k] = r["spec_cands"][k]
    return {k: v for k, v in out.items() if v is not None or k == "base"}


def full_candidates(r: dict) -> dict:
    """Every candidate (raw) of Q4 for one task: name -> probability."""
    c = {"v1.1": r["p_m1"], "nearest": r["p_m0"]}
    for m in r["ctx"]:
        c[f"copy:{m['id']}"] = m["p"]
    c.update(r["spec_cands"])
    return c


class Table:
    """Aligned arrays: y, strata, events, v1.1/v1.2/nearest/base predictions and their KLs."""

    def __init__(self, rows):
        self.rows = rows
        self.y = np.array([r["y"] for r in rows])
        self.st = np.array([r["stratum"] for r in rows])
        self.ev = [r["event"] for r in rows]
        self.n = len(rows)
        self.p_m1 = np.array([r["p_m1"] for r in rows])
        self.p_m0 = np.array([r["p_m0"] for r in rows])
        self.base = np.array([V12_BASE[s] for s in self.st])
        self.p_v12 = shrink(self.p_m1, self.st, V12_LAMBDA, V12_BASE)
        self.kl = {"v1.1": kl_vec(self.y, self.p_m1), "v1.2": kl_vec(self.y, self.p_v12),
                   "nearest": kl_vec(self.y, self.p_m0), "base": kl_vec(self.y, self.base)}

    def shrunk(self, i: int, p: float) -> float:
        return float(shrink(np.array([p]), [self.st[i]], V12_LAMBDA, V12_BASE)[0])

    def oracle(self, kind: str = "all"):
        """Per-task best candidate by train truth (UPPER BOUND: it reads the truth).
        kind: 'all'        = every Q4 candidate (every single-market copy, v1.1, nearest, base, ladder and partition
                             variants), each raw and v1.2-shrunk;
              'structured' = all minus the per-market copies (keeps nearest, v1.1, base, ladder, partition);
              'menu'       = only the rank-based menu the realistic selector can choose from (+ base).
        Returns (min KL per task, winning candidate name per task, number of candidates per task)."""
        best = np.full(self.n, np.inf)
        names, ncand = [None] * self.n, np.zeros(self.n, int)
        for i, r in enumerate(self.rows):
            if kind == "menu":
                cand = {k: v for k, v in menu_raw(r).items() if v is not None}
            else:
                cand = full_candidates(r)
                if kind == "structured":
                    cand = {k: v for k, v in cand.items() if not k.startswith("copy:")}
            cand["base"] = V12_BASE[r["stratum"]]
            keys = list(cand)
            raw = np.array([cand[k] for k in keys])
            sh = shrink(raw, [r["stratum"]] * len(raw), V12_LAMBDA, V12_BASE)
            allp = np.concatenate([raw, sh])
            allk = keys + [k + "|s" for k in keys]
            kl = kl_vec(r["y"], allp)
            j = int(np.argmin(kl))
            best[i], names[i], ncand[i] = kl[j], allk[j], len(allk)
        return best, names, ncand
