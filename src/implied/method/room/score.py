"""What the conversations show: do they add up or split the difference, who gives in, and which number is nearest to the hidden price (SMOKE)."""

from __future__ import annotations

import json
import random
import statistics
from pathlib import Path
from typing import Callable, Optional, Sequence

from ...live.score import kl
from ..arithmetic import expit, logit
from .talk import CONTROLS, MAX_ROUNDS, _load, game_state, made_up, rounds_of
from .tasks import load_tasks

__all__ = ["numbers", "slope", "boot", "game_row", "report", "NUMBERS"]

NUMBERS = ("start", "a", "b", "mean", "mid", "pool", "agreed")   # keys of ``numbers``
BOOTS, SEED = 2000, 20261223


def _in(p: float) -> float:
    return min(0.995, max(0.005, p))


def numbers(p0: float, pa: float, pb: float, last_a: Optional[float] = None, last_b: Optional[float] = None) -> dict:
    """The candidate answers from the start and both first answers (chances from 0 to 1)."""
    l0, la, lb = logit(p0), logit(pa), logit(pb)
    out = {"start": p0, "a": pa, "b": pb, "mean": (pa + pb) / 2, "mid": expit((la + lb) / 2), "pool": _in(expit(la + lb - l0))}
    if last_a is not None:
        out["agreed"] = expit((logit(last_a) + logit(last_b)) / 2)
    return out


def slope(pairs: Sequence[tuple]) -> Optional[float]:
    """The slope through zero of y on x: sum(x y) / sum(x^2)."""
    d = sum(x * x for x, _ in pairs)
    return sum(x * y for x, y in pairs) / d if d > 1e-12 else None


def boot(rows: list, stat: Callable[[list], Optional[float]], boots: int = BOOTS) -> dict:
    """``stat`` of the rows with a 95% interval from resampling clusters (events)."""
    rows = [r for r in rows if r is not None]
    by: dict = {}
    for r in rows:
        by.setdefault(r["cluster"], []).append(r)
    keys, rng, got = sorted(by), random.Random(SEED), []
    if len(keys) >= 5:  # an interval from fewer events would only look like one
        for _ in range(boots):
            v = stat([r for k in rng.choices(keys, k=len(keys)) for r in by[k]])
            if v is not None:
                got.append(v)
        got.sort()
    ci = [got[int(0.025 * len(got))], got[min(len(got) - 1, int(0.975 * len(got)))]] if got else None
    return {"value": stat(rows) if rows else None, "ci95": ci, "n": len(rows), "events": len(keys)}


def game_row(task: dict, d: Path, max_rounds: int = MAX_ROUNDS) -> Optional[dict]:
    """One finished (or stopped) game in numbers; None without both first answers."""
    g = game_state(d, max_rounds)
    if not g["rounds"]:
        return None
    a, b = [[r[s]["percent"] / 100 for r in g["rounds"]] for s in "AB"]
    p0 = task["start"]["p"]
    x = numbers(p0, a[0], b[0], a[-1], b[-1])
    l0 = logit(p0)
    gap = logit(b[0]) - logit(a[0])
    row = {"id": task["id"], "cluster": task["cluster"], "end": g["end"] or "open", "exchanges": len(g["rounds"]) - 1, "a": a, "b": b, "numbers": x, "gap": gap,
           "shift_a": logit(a[0]) - l0, "shift_b": logit(b[0]) - l0, "final": logit(x["agreed"]) - l0, "move_a": logit(a[-1]) - logit(a[0]), "move_b": logit(b[-1]) - logit(b[0]),
           "unreadable": sum(bool(r[s].get("unreadable")) for r in g["rounds"] for s in "AB"), "controls": {}}
    for side, own, other, last, pre in (("A", a[0], b[0], a, "a_"), ("B", b[0], a[0], b, "")):
        c, real, fake = row["controls"], logit(other) - logit(own), made_up(task["id"], 100 * own) / 100
        if len(last) > 1:
            c[pre + "real"] = {"gap": real, "move": logit(last[1]) - logit(own), "saw": other, "to": last[1]}
        got = {}
        for name in CONTROLS:
            y = _load(d / f"{'ca' if side == 'A' else 'c'}_{name}.json")
            if y and y["percent"] is not None:
                got[name] = (logit(y["percent"] / 100) - logit(own), y)
        for name, (move, y) in got.items():
            if name in ("mute", "fake", "dice"):
                saw = other if name == "mute" else fake
                c[pre + name] = {"gap": logit(saw) - logit(own), "move": move, "saw": saw, "to": y["percent"] / 100, "reason": y["reason"]}
        # nobody spoke: any movement is noise. It is measured along the REAL gap, because a first answer that was low by chance is far from the partner's AND tends to come back up by itself.
        if "alone" in got:
            c[pre + "alone"] = {"gap": real, "move": got["alone"][0], "saw": None, "to": got["alone"][1]["percent"] / 100, "reason": got["alone"][1]["reason"]}
        more = [m for n, (m, _) in got.items() if n.startswith("again")]
        if more:
            c[pre + "again"] = {"gap": real, "move": statistics.fmean(more), "saw": None, "throws": [round(expit(logit(own) + m), 4) for m in more], "sd": statistics.stdev([0.0, *more])}
    return row


def _pull(rows: list, c: str) -> dict:
    """How far towards the shown number: 0 = not at all, 1 = all the way."""
    return boot([r for r in rows if (r["controls"].get(c) or {}).get("gap") is not None], lambda rs: slope([(r["controls"][c]["gap"], r["controls"][c]["move"]) for r in rs]))


def _mean(rows: list, c: str, key: str) -> dict:
    """The average size of a movement (or the spread of repeated answers), in log-odds."""
    return boot([r for r in rows if c in r["controls"]], lambda rs: statistics.fmean(abs(r["controls"][c][key]) for r in rs) if rs else None)


def _net(rows: list, c: str, base: str) -> dict:
    """The pull of ``c`` minus the pull of ``base`` on the same questions: what the partner adds to noise."""
    f = lambda rs, x: slope([(r["controls"][x]["gap"], r["controls"][x]["move"]) for r in rs])  # noqa: E731
    return boot([r for r in rows if c in r["controls"] and base in r["controls"]], lambda rs: None if f(rs, c) is None or f(rs, base) is None else f(rs, c) - f(rs, base))


def report(out, max_rounds: Optional[int] = None) -> dict:
    out = Path(out)
    max_rounds = max_rounds or rounds_of(out)
    tasks = load_tasks(out)
    hidden = json.loads((out / "hidden.json").read_text(encoding="utf-8")) if (out / "hidden.json").exists() else {}
    rows = [r for r in (game_row(t, out / "games" / t["id"], max_rounds) for t in tasks) if r and r["exchanges"] >= 1]
    k = boot(rows, lambda rs: slope([(r["shift_a"] + r["shift_b"], r["final"]) for r in rs]))
    same = [r for r in rows if r["shift_a"] * r["shift_b"] > 0]
    rep = {"label": "SMOKE: no outcome is known; the yardstick is a market price", "folder": out.name, "n": len(rows), "events": len({r["cluster"] for r in rows}), "rows": rows,
           "adding_up_k": k, "same_direction": {"n": len(same), "beyond_both": sum(1 for r in same if r["final"] * (1 if r["shift_a"] > 0 else -1) > max(abs(r["shift_a"]), abs(r["shift_b"])) + 1e-9)},
           "a_travelled": boot(rows, lambda rs: slope([(r["gap"], r["move_a"]) for r in rs])), "b_travelled": boot(rows, lambda rs: slope([(-r["gap"], r["move_b"]) for r in rs])),
           "pull": {c: _pull(rows, c) for c in ("real", "alone", "again", "mute", "fake", "dice", "a_real", "a_alone", "a_again", "a_dice")},
           "net": {"real - alone": _net(rows, "real", "alone"), "real - again": _net(rows, "real", "again"), "real - dice": _net(rows, "real", "dice"), "a_real - a_alone": _net(rows, "a_real", "a_alone")},
           "noise": {side: {"alone": _mean(rows, pre + "alone", "move"), "again_sd": _mean(rows, pre + "again", "sd"), "real": _mean(rows, pre + "real", "move")} for side, pre in (("A", "a_"), ("B", ""))},
           "ends": {e: sum(r["end"] == e for r in rows) for e in sorted({r["end"] for r in rows})}, "unreadable": sum(r["unreadable"] for r in rows)}
    priced = [dict(r, price=hidden[r["id"]]["price"]) for r in rows if hidden.get(r["id"])]
    if priced:
        dist = {"kl": lambda p, q: kl(p, _in(q)), "brier": lambda p, q: (p - q) ** 2}
        rep["distance"] = {m: {x: boot(priced, lambda rs, x=x, f=f: statistics.fmean(f(r["price"], r["numbers"][x]) for r in rs) if rs else None) for x in NUMBERS} for m, f in dist.items()}
        rep["paired"] = {m: {f"{x} - {y}": boot(priced, lambda rs, x=x, y=y, f=f: statistics.fmean(f(r["price"], r["numbers"][x]) - f(r["price"], r["numbers"][y]) for r in rs) if rs else None)
                             for x, y in [("agreed", y) for y in ("mean", "mid", "pool", "a", "b", "start")] + [("pool", "mean"), ("pool", "mid")]} for m, f in dist.items()}
        rep["prices"] = {r["id"]: r["price"] for r in priced}
    return rep
