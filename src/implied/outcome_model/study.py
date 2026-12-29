"""Why did training not help? A study inside the training months only (amendment 6, point 3). Exploratory.

``run`` is one queue job: one setting with one seed, for its blocks. ``report`` puts the finished ones together. Only training
rows and training answers are opened; the tuning ledger is neither read nor written, and nothing here can change the candidate.
"""

from __future__ import annotations

import datetime as dt
import json
from collections import defaultdict
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from . import baselines as B, data as D
from .messages import clip
from .models import progress, read_jsonl, write_json
from .scoring import BOOT_SEED, auc, brier, ece, logit, paired_interval, sigmoid

__all__ = ["BLOCKS", "RUNS", "SEEDS", "split_block", "subset", "run", "factor", "report"]

BLOCKS = {"1": ("2026-02-01", "2026-05-01"), "2": ("2026-05-01", "2026-07-01")}  # first day, first day after
SEEDS = (0, 1, 2)
# setting -> (what differs from the trainer's defaults, blocks, share of the events)
_M17, _M4, _N17 = {"size": "1.7b", "anchor": "baseline"}, {"size": "4b", "anchor": "baseline"}, {"size": "1.7b", "anchor": "none"}
RUNS = {"M17": (_M17, "12", 1.0), "M4": (_M4, "12", 1.0), "N17": (_N17, "12", 1.0),
        "M17e1": ({**_M17, "epochs": 1}, "12", 1.0), "M17lr": ({**_M17, "lr": 3e-5}, "12", 1.0),
        **{f"{n}x{k}": (c, "2", 1 / k) for n, c in (("M17", _M17), ("N17", _N17)) for k in (2, 4, 8)}}


def split_block(rows: Sequence[dict], labels: Mapping[str, dict], block: str) -> tuple:
    """(rows to learn from, rows to score) of a block. Learned from: events whose every row was settled before the first day."""
    lo, hi = BLOCKS[block]
    start = dt.datetime.fromisoformat(lo).replace(tzinfo=dt.timezone.utc).timestamp()
    events: dict = defaultdict(list)
    for r in rows:
        events[r["event_id"]].append(r)
    val = {e for e, rs in events.items() if all(str(r["as_of"])[:10] >= lo and str(r["deadline"])[:10] < hi for r in rs)}
    taken = {events[e][0]["cluster_id"] for e in val}
    fit = {e for e, rs in events.items()
           if rs[0]["cluster_id"] not in taken and all(float(labels[r["row_id"]]["settled_ts"]) < start for r in rs)}
    return [r for r in rows if r["event_id"] in fit], [r for r in rows if r["event_id"] in val]


def subset(rows: Sequence[dict], share: float, seed: int) -> list:
    """The first ``share`` of the events in this seed's hash order; a smaller share is always inside a larger one."""
    ids = sorted({r["event_id"] for r in rows}, key=lambda e: (D.hash_int(f"study|{seed}", str(e)), str(e)))
    keep = set(ids[:max(2, round(share * len(ids)))])
    return [r for r in rows if r["event_id"] in keep]


def run(data, name: str, seed: int, out, *, device: str = "cuda", size: str = "") -> dict:
    """Train and forecast one setting with one seed; goes on after a stop. ``size``: another model, for tests only."""
    from . import trainer as T

    rows = D.load_rows(data, "train")
    labels = D.load_labels(data, "train", rows)
    settings, blocks, share = RUNS[name]
    settings = {**settings, **({"size": size} if size else {})}
    news = bool(json.loads((Path(data) / "manifest.json").read_text(encoding="utf-8"))["headlines"])
    facts = {}
    for b in blocks:
        fit, val = split_block(rows, labels, b)
        fit = subset(fit, share, seed)
        folder = Path(out) / f"{name}-s{seed}" / f"block{b}"
        base = {r["row_id"]: float(p) for part in (fit, val) for r, p in zip(part, B.b1(part))}
        cfg = T.Config(**settings, field="prompt" if news else "prompt_nonews", seed=seed)
        try:
            t = T.train(cfg, fit, labels, folder, anchors=base, device=device, data_key=f"study {D.version_of(data)} {b}", label=f"{name}-s{seed} block {b}")
        except T.SelfStop as e:
            facts[b] = {"status": "self_stopped", "why": str(e)}
            continue
        T.predict(folder, val, folder / "val.jsonl", anchors=base, device=device, label=f"{name}-s{seed} block {b} forecasts")
        facts[b] = {"status": "ok", "events": t["events"], "rows": t["rows"], "steps": t["steps"], "loss_first_20": t["loss_first_20"],
                    "loss_last_20": t["loss_last_20"], "seconds": t["sum_step_s"], "scored_events": len({r["event_id"] for r in val})}
    d = {"name": name, "seed": seed, "blocks": facts, "dataset": D.version_of(data), "data": "TRAINING months, exploratory"}
    write_json(Path(out) / f"{name}-s{seed}" / "done.json", d)
    progress(f"study {name}-s{seed}: finished")
    return d


# ------------------------------------------------------------------ the sums
def _logistic(x: np.ndarray, y: np.ndarray, w: np.ndarray, offset=0.0) -> np.ndarray:
    """Weighted logistic regression by Newton's steps with a trace of a penalty, so that a resample cannot run away.
    ``offset``: log-odds that count in full, with a slope of 1 that is not fitted."""
    beta, ridge = np.zeros(x.shape[1]), 1e-3 * np.eye(x.shape[1])
    for _ in range(40):
        p = sigmoid(offset + x @ beta)
        step = np.linalg.solve((x * (w * p * (1 - p))[:, None]).T @ x + ridge, x.T @ (w * (y - p)) - ridge @ beta)
        beta = beta + np.clip(step, -5, 5)
        if np.abs(step).max() < 1e-8:
            break
    return beta


def factor(base: np.ndarray, corr: np.ndarray, y: np.ndarray, clusters: Sequence, draws: int = 2000) -> dict:
    """How much of the model's correction (in log-odds) was deserved, with an interval over whole clusters (amendment 7).

    ``factor``: the rule's log-odds count in full, as they did for the model; the number says how much of the correction to put on top.
    ``beyond a rescaled rule``: the rule may be stretched or shrunk first. Near 0 while ``factor`` is near 1 means: the model only
    repaired the size of the rule's numbers and added nothing about the single question."""
    one = np.ones(len(y))
    x, free = np.column_stack([one, corr]), np.column_stack([one, corr, base])
    names = sorted(set(clusters))
    at = np.array([names.index(c) for c in clusters])
    rng, got, got_free = np.random.default_rng(BOOT_SEED), [], []
    for _ in range(draws):
        w = np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names))[at].astype(float)
        got.append(_logistic(x, y, w, base)[1])
        got_free.append(_logistic(free, y, w)[1])
    (lo, hi), (lo2, hi2) = np.percentile(got, [2.5, 97.5]), np.percentile(got_free, [2.5, 97.5])
    return {"factor": float(_logistic(x, y, one, base)[1]), "lo": float(lo), "hi": float(hi),
            "beyond a rescaled rule": {"factor": float(_logistic(free, y, one)[1]), "lo": float(lo2), "hi": float(hi2)}}


def report(data, out) -> dict:
    """Everything the amendment promised, from the settings whose three seeds are finished; the others are named."""
    rows = D.load_rows(data, "train")
    labels = D.load_labels(data, "train", rows)
    val = {b: D.primary(split_block(rows, labels, b)[1]) for b in BLOCKS}
    res: dict = {"data": "TRAINING months, exploratory: no claim about the test", "settings": {}, "not finished": []}
    per_seed: dict = {}

    def table(name, blocks):
        rs = [r for b in blocks for r in val[b]]
        y = np.array([labels[r["row_id"]]["outcome"] for r in rs], float)
        base = B.b1(rs)
        ps = per_seed[name]
        return rs, y, base, [np.array([ps[s][r["row_id"]] for r in rs]) for s in SEEDS]

    for name, (_, blocks, share) in RUNS.items():
        got = {}
        for s in SEEDS:
            f = Path(out) / f"{name}-s{s}"
            d = json.loads((f / "done.json").read_text(encoding="utf-8")) if (f / "done.json").exists() else None
            if d and all(x["status"] == "ok" for x in d["blocks"].values()):
                got[s] = {x["row_id"]: clip(x["p"]) for b in blocks for x in read_jsonl(f / f"block{b}" / "val.jsonl")}
        if len(got) < len(SEEDS):
            res["not finished"].append(name)
            continue
        per_seed[name] = got
        rs, y, base, p = table(name, blocks)
        cl = [str(r["cluster_id"]) for r in rs]
        err, e0 = np.mean([(q - y) ** 2 for q in p], axis=0), (base - y) ** 2
        z = np.mean([logit(q) for q in p], axis=0)
        x = {"blocks": blocks, "share": share, "events": len(rs), "clusters": len(set(cl)), "brier": float(err.mean()), "seeds": [brier(q, y) for q in p],
             "auc": float(np.mean([auc(q, y) for q in p])), "calibration error": float(np.mean([ece(q, y) for q in p])),
             "counting rule": brier(base, y), "counting rule auc": auc(base, y), "minus the counting rule": paired_interval(err - e0, cl),
             "by block": {b: paired_interval((err - e0)[m], [c for c, k in zip(cl, m) if k]) for b in blocks
                          for m in [np.array([r["row_id"] in {v["row_id"] for v in val[b]} for r in rs])]}}
        if RUNS[name][0]["anchor"] == "baseline":
            corr = z - logit(base)
            half = sigmoid(logit(base) + corr / 2)
            x["correction deserved"] = factor(logit(base), corr, y, cl)
            x["three seeds averaged"] = brier(sigmoid(z), y)
            x["corrections halved"] = {"brier": brier(half, y), "minus the counting rule": paired_interval((half - y) ** 2 - e0, cl)}
        res["settings"][name] = x
    for n in ("M17", "N17"):
        if n in per_seed and f"{n}x2" in per_seed:
            rs, y, _, full = table(n, "2")
            _, _, _, half = table(f"{n}x2", "2")
            d = np.mean([(q - y) ** 2 for q in full], axis=0) - np.mean([(q - y) ** 2 for q in half], axis=0)
            res[f"{n}: all events minus half of them (block 2)"] = paired_interval(d, [str(r["cluster_id"]) for r in rs])
            res[f"{n}: brier on block 2 with all events"] = float(np.mean([brier(q, y) for q in full]))
    if {"M17e1", "M17x2"} <= set(per_seed):  # the same number of steps, twice the events (amendment 7)
        rs, y, _, all_once = table("M17e1", "2")
        _, _, _, half_twice = table("M17x2", "2")
        d = np.mean([(q - y) ** 2 for q in all_once], axis=0) - np.mean([(q - y) ** 2 for q in half_twice], axis=0)
        res["same steps, all events once minus half of them twice (block 2)"] = paired_interval(d, [str(r["cluster_id"]) for r in rs])
    return res
