"""H1, the calibrator of step 6 (DESIGN_method_v0.md, signal 5): Platt scaling, then a shrink to the base rate.

    q = clip((1 - w) * expit(a + b * logit(q_raw)) + w * base_rate)            (arithmetic.apply_h1, the one form)

    python -m implied.method h1 fit   --records R [...] --targets T [...] --mode M --cutoff TS --out params.json
                                      [--leaks L ...] [--resolutions F ...] [--kind K] [--arm A] [--drop-unusable]
    python -m implied.method h1 apply --records R --params params.json --out R2

THE DATE SPLIT. The fit uses forecasts made strictly before ``cutoff`` AND whose label was known by then (a t+7 price is
known 7 days after as_of): otherwise the fit would carry news from after the cutoff. It REFUSES (``H1Error``) if any
training pair breaks this or has no label; nothing is dropped unless ``--drop-unusable`` asks for it, and then the count
is in the file. ``apply`` refuses records made before the cutoff, and records of another arm.

THE FIT (deterministic: pairs are sorted, folds come from a seeded hash; no numpy). Labels y are prices or outcomes in
[0, 1]; the loss is the cross-entropy, which is KL(y, q) plus a constant.
1. a, b: Newton on the cross-entropy plus RIDGE/2 * (a^2 + (b - 1)^2), so little data stays near the identity; b >= 0.
2. base_rate: the mean label of the training pairs, inside [0.01, 0.99].
3. w: the weight in [0, 1] that minimises the cross-entropy of OUT-OF-FOLD Platt predictions (5 folds of whole clusters).
   On the Platt fit's own training data w would be about 0 by construction; out of fold it measures over-confidence.
With fewer than MIN_N = 30 pairs or MIN_CLUSTERS = 10 clusters the result is the identity, and the file says why.

D-49 ("no data from 2026-12-01 on in training sets"): our own forecasts are all later than that, so using a fitted H1
needs an explicit exception from the architecture chat. Until then: implemented, not adopted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional, Sequence

from .arithmetic import apply_h1, clip, expit, logit
from .schema import ForecastRecord, dump_records, parse_utc, record_from_dict, record_to_dict
from .scoring import (EPS, LAYERS, MODES, TargetIndex, arm_of, build_rows, load_leaks, load_records, load_resolutions,
                      parse_now)
from .version import METHOD_VERSION

H1_VERSION = "h1-v0.1"
MIN_N = 30
MIN_CLUSTERS = 10
FOLDS = 5
RIDGE = 1.0
SEED = 20261212


class H1Error(ValueError):
    """A fit or an application that would break the date split."""


@dataclass(frozen=True)
class Pair:
    record_id: str
    cluster: str
    as_of: str
    q_raw: float
    y: Optional[float]
    label_at: Optional[str]        # when the label became known


# --------------------------------------------------------------------------- the numbers

def cross_entropy(y: float, p: float) -> float:
    p = clip(p)
    return -(y * math.log(p) + (1.0 - y) * math.log(1.0 - p))


def fit_platt(xs: Sequence[float], ys: Sequence[float], ridge: float = RIDGE) -> tuple[float, float]:
    """(a, b) minimising sum CE(y, expit(a + b x)) + ridge/2 (a^2 + (b-1)^2); b >= 0. Convex: damped Newton."""
    def loss(a: float, b: float) -> float:
        s = ridge / 2 * (a * a + (b - 1) ** 2)
        for x, y in zip(xs, ys):
            z = a + b * x
            s += max(z, 0.0) + math.log1p(math.exp(-abs(z))) - y * z
        return s

    def solve(a: float, b: float, free_b: bool) -> tuple[float, float]:
        cur = loss(a, b)
        for _ in range(100):
            ga, gb, haa, hab, hbb = ridge * a, ridge * (b - 1), ridge, 0.0, ridge
            for x, y in zip(xs, ys):
                p = expit(a + b * x)
                v = p * (1 - p)
                ga += p - y
                gb += (p - y) * x
                haa, hab, hbb = haa + v, hab + v * x, hbb + v * x * x
            if free_b:
                det = haa * hbb - hab * hab
                da, db = (hbb * ga - hab * gb) / det, (haa * gb - hab * ga) / det
            else:
                da, db = ga / haa, 0.0
            step = 1.0
            while step > 1e-8 and loss(a - step * da, b - step * db) > cur:
                step /= 2
            a, b = a - step * da, b - step * db
            new = loss(a, b)
            if cur - new < 1e-12:
                break
            cur = new
        return a, b

    a, b = solve(0.0, 1.0, True)
    return (a, b) if b >= 0 else solve(0.0, 0.0, False)


def _argmin_unit(f: Callable[[float], float], steps: int = 60) -> float:
    """The minimum of a convex f on [0, 1] (ternary search; the ends are checked)."""
    lo, hi = 0.0, 1.0
    for _ in range(steps):
        m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if f(m1) <= f(m2):
            hi = m2
        else:
            lo = m1
    return min((0.0, (lo + hi) / 2, 1.0), key=f)


def _base(ys: Sequence[float]) -> float:
    return min(max(sum(ys) / len(ys), EPS), 1 - EPS)


def folds_of(clusters: Sequence[str], k: int = FOLDS, seed: int = SEED) -> dict[str, int]:
    """Whole clusters to folds, in a seeded hash order (round robin, so no fold is empty from k clusters on)."""
    order = sorted(set(clusters), key=lambda c: hashlib.sha256(f"{seed}:{c}".encode()).hexdigest())
    return {c: i % k for i, c in enumerate(order)}


def check_split(pairs: Sequence[Pair], cutoff: datetime) -> None:
    """Raise H1Error unless every pair was forecast before the cutoff and labelled by it."""
    bad = []
    for p in pairs:
        if parse_utc(p.as_of) >= cutoff:
            bad.append(f"{p.record_id}: as_of {p.as_of} is on or after the cutoff")
        elif p.y is None:
            bad.append(f"{p.record_id}: no label")
        elif not p.label_at or parse_utc(p.label_at) > cutoff:
            bad.append(f"{p.record_id}: its label was known only at {p.label_at}, after the cutoff")
    if bad:
        raise H1Error(f"{len(bad)} of {len(pairs)} training records cannot be used with cutoff {cutoff.isoformat()}: "
                      + "; ".join(bad[:5]) + (" ..." if len(bad) > 5 else ""))


def fit(pairs: Sequence[Pair], cutoff: str, arm: str = "", kind: str = "", seed: int = SEED) -> dict:
    """The params file (see the module docstring). Raises H1Error when the date split does not hold."""
    cut = parse_utc(cutoff)
    check_split(pairs, cut)
    pairs = sorted(pairs, key=lambda p: (p.as_of, p.record_id))
    clusters = [p.cluster for p in pairs]
    info = {"cutoff": cutoff, "n": len(pairs), "n_clusters": len(set(clusters)), "target_kind": kind, "arm": arm,
            "first_as_of": pairs[0].as_of if pairs else None, "last_as_of": pairs[-1].as_of if pairs else None,
            "last_label_at": max((p.label_at for p in pairs), key=parse_utc) if pairs else None, "ridge": RIDGE,
            "folds": FOLDS, "seed": seed,
            "records_sha256": hashlib.sha256("\n".join(p.record_id for p in pairs).encode()).hexdigest()}
    out = {"h1_version": H1_VERSION, "method_version": METHOD_VERSION, "method": "identity", "params": {}, "why": "", "fit": info}
    if len(pairs) < MIN_N or len(set(clusters)) < MIN_CLUSTERS:
        out["why"] = (f"identity: {len(pairs)} records in {len(set(clusters))} clusters; "
                      f"a fit needs {MIN_N} and {MIN_CLUSTERS}")
        return out
    xs, ys = [logit(p.q_raw) for p in pairs], [float(p.y) for p in pairs]
    fold = folds_of(clusters, FOLDS, seed)
    held = [0.0] * len(pairs)
    held_base = [0.0] * len(pairs)
    for k in range(FOLDS):
        tr = [i for i, c in enumerate(clusters) if fold[c] != k]
        a, b = fit_platt([xs[i] for i in tr], [ys[i] for i in tr])
        base = _base([ys[i] for i in tr])
        for i, c in enumerate(clusters):
            if fold[c] == k:
                held[i], held_base[i] = expit(a + b * xs[i]), base
    mean = lambda ps: sum(cross_entropy(y, p) for y, p in zip(ys, ps)) / len(ys)
    mixed = lambda w: [(1 - w) * p + w * b for p, b in zip(held, held_base)]
    w = _argmin_unit(lambda v: mean(mixed(v)))
    a, b = fit_platt(xs, ys)
    params = {"a": a, "b": b, "w": w, "base_rate": _base(ys)}
    out.update(method="H1", params=params, why="fitted")
    info["cross_entropy"] = {"identity": mean([p.q_raw for p in pairs]), "platt_out_of_fold": mean(held),
                             "platt_and_shrink_out_of_fold": mean(mixed(w)),
                             "h1_in_sample": mean([apply_h1(p.q_raw, params) for p in pairs])}
    return out


def apply(record: ForecastRecord, fitted: dict) -> ForecastRecord:
    """The record with the fitted calibration. Refuses records made before the fit's cutoff or by another arm."""
    if parse_utc(record.as_of) < parse_utc(fitted["fit"]["cutoff"]):
        raise H1Error(f"{record.record_id}: as_of {record.as_of} is before the fit's cutoff {fitted['fit']['cutoff']}")
    if fitted["fit"].get("arm") and arm_of(record) != fitted["fit"]["arm"]:
        raise H1Error(f"{record.record_id}: arm {arm_of(record)} but H1 was fitted on {fitted['fit']['arm']}")
    d = record_to_dict(record)
    q = apply_h1(d["updates"]["q_raw"], fitted["params"]) if fitted["method"] == "H1" else d["updates"]["q_raw"]
    d["calibration"] = {"method": fitted["method"], "params": dict(fitted["params"]), "q": q}
    d["q"] = q
    for c in d["coherence"]:
        if "self" in c["values"]:
            c["values"]["self"] = q
    d["chain"] = {"prev_hash": None, "hash": None}        # the content changed: the old entry pins the old record
    if d["coherence"]:
        d["notes"] = " ".join(x for x in (d.get("notes"), f"[{H1_VERSION}: q recalibrated after the coherence step; its ok "
                                          "values were judged on the q before]") if x)
    return record_from_dict(d)


# --------------------------------------------------------------------------- command

def pairs_from(records: Sequence[ForecastRecord], index: TargetIndex, mode: str, kind: str, resolutions: dict,
               leaks: Optional[dict], now: datetime) -> tuple[list[Pair], list[str]]:
    """(pairs, flagged or unscanned record ids left out). Records without a label become pairs with y = None, so the
    fit refuses them instead of losing them."""
    rows, left = build_rows(records, index, mode, kind, (), ("kl",), leaks, resolutions, now)
    by_task = {}
    for r in records:
        t = index.find(record_to_dict(r)) if r.mode == mode else None
        if t:
            by_task[t["task_id"]] = r
    out, skipped = [], []
    for row in rows:
        if leaks is not None and mode != "forecast" and (row["flagged"] or row["scan"] != "complete") or row["flagged"]:
            skipped.append(row["record_id"])
            continue
        t = index.by_id[row["task_id"]]
        spec = next(s for s in t["targets"] if s["kind"] == kind)
        res = resolutions.get((row["task_id"], kind)) or {}
        out.append(Pair(row["record_id"], row["cluster"], by_task[row["task_id"]].as_of, row["q_raw"], row["y"],
                        res.get("resolved_at") or spec["due_utc"]))
    for p in left["pending"]:
        r = by_task[p["task_id"]]
        out.append(Pair(r.record_id, "", r.as_of, r.updates.q_raw, None, None))
    return out, skipped


def _fit_command(a: argparse.Namespace) -> int:
    kind = a.kind or LAYERS[a.mode][0][1]
    if a.mode != "forecast" and (a.kind or "price_at_as_of") != "price_at_as_of":
        raise H1Error(f"{a.mode} has only the target price_at_as_of")
    if a.mode == "forecast" and kind == "price_at_as_of":
        raise H1Error("forecast mode shows the price at as_of: fit on price_t_plus_7 or outcome")
    if a.mode != "forecast" and not a.leaks:
        raise H1Error("this mode needs --leaks: flagged records never train the calibrator")
    records, bad = load_records(a.records)
    records = [r for r in records if r.mode == a.mode and (not a.arm or arm_of(r) == a.arm)]
    arms = sorted({arm_of(r) for r in records})
    if len(arms) != 1:
        raise H1Error(f"records of {len(arms)} arms {arms}: H1 is fitted per arm, pass --arm")
    cut = parse_utc(a.cutoff)
    pairs, skipped = pairs_from(records, TargetIndex.load(a.targets), a.mode, kind, load_resolutions(a.resolutions),
                                load_leaks(a.leaks) if a.leaks else None, parse_now(a.now))
    dropped = []
    if a.drop_unusable:
        keep = []
        for p in pairs:
            try:
                check_split([p], cut)
                keep.append(p)
            except H1Error:
                dropped.append(p.record_id)
        pairs = keep
    out = fit(pairs, a.cutoff, arms[0], kind)
    out["fit"].update(mode=a.mode, n_dropped_unusable=len(dropped), n_left_out_by_leak_scan=len(skipped), n_invalid=len(bad))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    print("note: D-49 bars data from 2026-12-01 on from training sets; using this fit needs an explicit exception",
          file=sys.stderr)
    return 0


def _apply_command(a: argparse.Namespace) -> int:
    fitted = json.loads(Path(a.params).read_text(encoding="utf-8-sig"))
    records, bad = load_records([a.records])
    if bad:
        raise H1Error(f"{len(bad)} invalid records, first: {bad[0]}")
    out = [apply(r, fitted) for r in records]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"method": fitted["method"], "params": fitted["params"], "n_records": dump_records(out, a.out),
                      "out": str(a.out)}, indent=2))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``h1 fit`` and ``h1 apply``: 0 ok, 1 refused (the date split, the arm, a missing label), 2 usage error."""
    ap = argparse.ArgumentParser(prog="python -m implied.method h1", description="Fit or apply the H1 calibrator.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit", help="fit on forecasts made and labelled before --cutoff")
    f.add_argument("--records", required=True, nargs="+")
    f.add_argument("--targets", required=True, nargs="+")
    f.add_argument("--mode", required=True, choices=MODES)
    f.add_argument("--kind", choices=("price_at_as_of", "price_t_plus_7", "outcome"), help="default: the mode's first target")
    f.add_argument("--cutoff", required=True, help="UTC time; training forecasts and their labels are earlier")
    f.add_argument("--leaks", nargs="+")
    f.add_argument("--resolutions", nargs="+", default=[])
    f.add_argument("--arm", help="runner id or runner/model, when the files hold several")
    f.add_argument("--drop-unusable", action="store_true", help="leave out late or unlabelled records instead of refusing")
    f.add_argument("--now")
    f.add_argument("--out", required=True)
    g = sub.add_parser("apply", help="write the records with the fitted calibration")
    g.add_argument("--records", required=True)
    g.add_argument("--params", required=True)
    g.add_argument("--out", required=True)
    try:
        args = ap.parse_args(list(argv) if argv is not None else None)
    except SystemExit as e:
        return int(e.code or 0)
    try:
        return _fit_command(args) if args.cmd == "fit" else _apply_command(args)
    except H1Error as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
