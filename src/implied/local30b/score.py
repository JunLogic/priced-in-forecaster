"""The report that is always shown, the one early readout, and the one outcome look (plan, "Scores, kept apart" and "Decision").

``counts``: how the model did its work; opens no price. ``early``: once, after all answers are in. ``log_outcomes``: settled answers as they come, prints
a count only. ``final``: once, not before 5 April 2027.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import time
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Sequence

from ..outcome_model.scoring import paired_interval
from . import digest, packets as P, step as X

BOOTS, SEED_INT = 10_000, int(digest("bootstrap")[:8], 16)
CLOSER, ENOUGH = 0.05, 0.90                                     # the bar of the early readout; share of all questions that must pass every check
OUTCOME_DAY = date(2027, 4, 5)
BESIDE = ("The formula is a weak opponent here: hardly any question has an earlier result, and many run longer than it was fitted for. Many packets hold no headline. "
          "The yardstick is a market price, not the outcome. A pass is therefore not 'the local model works', and a miss does not prove that local models cannot do it.")   # version 2: beside any result


def kl(price: float, p: float) -> float:
    """Distance of a forecast from the price, in nats; both kept from 1% to 99%. The same sum as everywhere in the project (a test compares)."""
    q, p = (min(max(float(x), 0.01), 0.99) for x in (price, p))
    return q * math.log(q / p) + (1 - q) * math.log((1 - q) / (1 - p))


def brier(y: float, p: float) -> float:
    return (float(p) - float(y)) ** 2


def _read(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _write(p: Path, x) -> None:
    Path(p).write_text(json.dumps(x, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def load(folder: Path) -> tuple[dict, list, dict, dict]:
    """(manifest, questions, {(arm, ticker): packet}, {arm: {ticker: answer}}) of a finished run. Every answer is worked out again from its reply."""
    folder = Path(folder)
    m = _read(folder / "manifest.json")
    for name, want in m["files_sha256"].items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != want:
            raise SystemExit(f"{name} is not the frozen file")
    from .run import answers_hash
    if (folder / "answers" / "DONE.json").exists() and _read(folder / "answers" / "DONE.json")["answers_sha256"] != answers_hash(folder):
        raise SystemExit("an answer was changed after the run had ended")
    qs, packets = _read(folder / "questions.json"), {(p["arm"], p["ticker"]): p for p in _read(folder / "packets.json")}
    got: dict = {a: {} for a in P.ARMS}
    for (arm, t), p in packets.items():
        f = folder / "answers" / arm / f"{t}.json"
        if not f.exists():
            raise SystemExit(f"arm {arm} is not finished: all {len(qs)} questions must have an answer first")
        r = _read(f)
        if r["packet"] != p["sha256"] or r["prompt_sha256"] != hashlib.sha256(X.prompt(p).encode()).hexdigest():
            raise SystemExit(f"{arm} {t}: the answer belongs to another packet or prompt")
        got[arm][t] = r
    formula = {q["ticker"]: q["formula"] for q in qs}
    for arm in got:
        for t, r in got[arm].items():
            again = X.empty(formula[t]) if not packets[arm, t]["items"] else X.outcome(packets[arm, t], r["tries"][-1].get("reply"), formula[t])
            if again["status"] != r["status"] or abs(again["p"] - r["p"]) > 1e-9:
                raise SystemExit(f"{arm} {t}: the stored forecast is not what its answer gives")
    return m, qs, packets, got


def counts(folder: Path) -> dict:
    """What the plan says must always be shown, for B and C."""
    m, qs, packets, got = load(folder)
    out = {}
    for arm, rows in got.items():
        s = Counter(r["status"] for r in rows.values())
        asked = [r for r in rows.values() if r["tries"]]
        why: Counter = Counter()
        for r in rows.values():
            if r["status"] == "fallback":
                why[r["why"][0]] += 1
        out[arm] = {"questions asked": len(qs), "forecasts produced": len(rows), "passed all checks": s["passed"] + s["empty"], "of these by the model": s["passed"],
                    "of these with an empty packet": s["empty"], "second tries": sum(len(r["tries"]) > 1 for r in asked), "fallbacks": s["fallback"], "why": dict(why.most_common()),
                    "median minutes": round(statistics.median([sum(t["seconds"] for t in r["tries"]) for r in asked]) / 60, 2) if asked else None,
                    "items judged": dict(Counter(x["direction"] for r in rows.values() if r["status"] == "passed" for x in r["items"])),
                    "forecasts the model moved": sum(bool(r["push"] and r["push"]["used"]) for r in rows.values())}
    return out


def _real(folder: Path, rehearsal: bool) -> None:
    """A rehearsal in a copy of the real folder must not open the real prices."""
    if not rehearsal and _read(folder / "answers" / "model.json")["model"] == "STAND-IN":
        raise SystemExit("these answers were invented by the stand-in: no price or outcome is opened for them")


def _interval(d: Sequence[float], clusters: Sequence[str]) -> dict:
    return paired_interval(d, clusters, n_boot=BOOTS, seed=SEED_INT)


def verdict(ci: dict, passed: int, n: int) -> dict:
    """The decision table, word for word. ``ci``: B minus A, KL; below 0 means that B is closer to the price."""
    ok = ci["diff"] <= -CLOSER and ci["hi"] < 0 and passed >= ENOUGH * n
    return {"earned one further proposal": ok,
            "says": "Earns ONE further bounded proposal, for Arjun to decide. Not a promotion." if ok
            else "Not promoted. Spending on the local model as a forecaster pauses. It may still write explanations."}


def early(folder: Path, rehearsal: bool = False) -> dict:
    """Agreement with the hidden price, once. Opens the prices, and from then on nothing may be asked. ``rehearsal``: for tests with made-up prices."""
    folder = Path(folder)
    m, qs, packets, got = load(folder)
    _real(folder, rehearsal)
    n = counts(folder)
    mark = folder / "HIDDEN" / "OPENED.json"
    if mark.exists():
        raise SystemExit("the early readout was already taken: it is read once")
    _write(mark, {"at": datetime.now(timezone.utc).isoformat()})   # from here on the look counts, whatever happens
    price = _read(folder / "HIDDEN" / "prices.json")
    ts, cl = [q["ticker"] for q in qs], [q["cluster"] for q in qs]
    a = {q["ticker"]: q["formula"] for q in qs}
    of = {"A": a, **{arm: {t: r["p"] for t, r in rows.items()} for arm, rows in got.items()}}
    diff = lambda f, x, y: [f(price[t], of[x][t]) - f(price[t], of[y][t]) for t in ts]
    kl_ba = _interval(diff(kl, "B", "A"), cl)
    signs = [i for t in ts for i in P.problems(packets["B", t], set(), price[t]) if "price" in i]
    used = lambda arm, t: got[arm][t]["push"]["used"] if got[arm][t]["push"] else 0.0
    both = [t for t in ts if got["B"][t]["status"] == got["C"][t]["status"] == "passed"]
    same = sum(abs(used("B", t) - used("C", t)) < 1e-9 for t in both)
    kl_bc = _interval(diff(kl, "B", "C"), cl)
    news = [any(x["kind"] == "headline" for x in packets["B", t]["items"]) for t in ts]
    part = lambda yes: _interval([d for d, h in zip(diff(kl, "B", "A"), news) if h is yes], [c for c, h in zip(cl, news) if h is yes]) if yes in news else None
    out = {"what": "early readout: agreement with the hidden market price. Not accuracy.", "questions": len(ts), "clusters": len(set(cl)), "how the model worked": n,
           "distance to the price": {arm: {"kl": statistics.fmean(kl(price[t], p[t]) for t in ts), "brier": statistics.fmean(brier(price[t], p[t]) for t in ts)} for arm, p in of.items()},
           "B minus A, KL": kl_ba, "B minus A, Brier (description only)": _interval(diff(brier, "B", "A"), cl), "decision": verdict(kl_ba, n["B"]["passed all checks"], len(ts)), "beside any result": BESIDE,
           "B minus A, KL, by evidence (description only)": {"with a headline": part(True), "without": part(False)},
           "diagnostic, decides nothing": {"B minus C, KL": kl_bc, "questions answered in both": len(both), "same total push in both": same,
                                           "of these, no push at all in either": sum(not used("B", t) and not used("C", t) for t in both)},
           "signs of the hidden price in a packet": signs}
    if out["decision"]["earned one further proposal"] and not kl_bc["hi"] < 0:
        out["decision"]["and"] = "B is not clearly better than C, so the gain does not come from reading the evidence. That belongs in the decision."
    _write(folder / "EARLY.json", out)
    return out


def log_outcomes(folder: Path, ask: Callable[[str], Optional[dict]], now: Optional[datetime] = None) -> dict:
    """Adds newly settled answers to ``HIDDEN/outcomes.json`` and returns counts only. ``ask(ticker)``: {"result": "yes" | "no" | "void", "at": ISO} or None."""
    folder = Path(folder)
    f = folder / "HIDDEN" / "outcomes.json"
    d = _read(f) if f.exists() else {"settled": {}, "monthly": []}
    qs = _read(folder / "questions.json")
    for q in qs:
        if q["ticker"] not in d["settled"] and (r := ask(q["ticker"])):
            d["settled"][q["ticker"]] = r
    n = {"month": f"{now or datetime.now(timezone.utc):%Y-%m}", "settled": len(d["settled"]), "of": len(qs), "void": sum(r["result"] == "void" for r in d["settled"].values())}
    d["monthly"] = [x for x in d["monthly"] if x["month"] != n["month"]] + [n]
    _write(f, d)
    return n


def final(folder: Path, today: Optional[date] = None, rehearsal: bool = False) -> dict:
    """Outcomes, one look on 5 April 2027: Brier, B minus A, on all settled questions, fallbacks included."""
    folder = Path(folder)
    if (today or date.today()) < OUTCOME_DAY:
        raise SystemExit(f"the outcome look is on {OUTCOME_DAY}: until then only counts")
    if (folder / "FINAL.json").exists() or (folder / "HIDDEN" / "OUTCOMES_OPENED.json").exists():
        raise SystemExit("the outcome look was already taken: it is read once")
    m, qs, _, got = load(folder)
    _real(folder, rehearsal)
    f = folder / "HIDDEN" / "outcomes.json"
    if not f.exists() or sum(r["result"] in ("yes", "no") for r in _read(f)["settled"].values()) < 2:
        raise SystemExit("fewer than two settled questions are logged (log-outcomes): the look is not used up")
    _write(folder / "HIDDEN" / "OUTCOMES_OPENED.json", {"at": datetime.now(timezone.utc).isoformat()})
    y = {t: float(r["result"] == "yes") for t, r in _read(folder / "HIDDEN" / "outcomes.json")["settled"].items() if r["result"] in ("yes", "no")}
    use = [q for q in qs if q["ticker"] in y]
    p = {"A": {q["ticker"]: q["formula"] for q in qs}, **{arm: {t: r["p"] for t, r in rows.items()} for arm, rows in got.items()}}
    ci = _interval([brier(y[q["ticker"]], p["B"][q["ticker"]]) - brier(y[q["ticker"]], p["A"][q["ticker"]]) for q in use], [q["cluster"] for q in use])
    out = {"what": "outcomes, the one look", "settled": len(use), "of": len(qs), "Brier": {arm: statistics.fmean(brier(y[q["ticker"]], v[q["ticker"]]) for q in use) for arm, v in p.items()},
           "B minus A, Brier": ci, "clearly better": ci["hi"] < 0}
    _write(folder / "FINAL.json", out)
    return out
