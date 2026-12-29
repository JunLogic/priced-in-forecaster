"""One self-contained page from finished conversations: ``DEMO/aumann_room.html``. Numbers and captions are made here; the drawing and the toy are in ``page.html``."""

from __future__ import annotations

import html
import json
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence

from ..arithmetic import logit
from . import ideal
from .score import report
from .talk import STILL, _day, _pct, game_state, rounds_of
from .tasks import load_tasks

__all__ = ["build", "captions", "verdict", "page_data", "NAMES"]

NAMES = {"A": "Sonnet", "B": "Qwen"}
SHORT = {"li-qiang-standing-committee": "Li Qiang", "darwin-port": "Darwin Port", "albanese-next-pm": "Albanese", "aukus-first-submarine-rotation": "AUKUS submarines",
         "china-trade-measure-australia": "China trade measure"}
CLOSE = 0.12     # log-odds: "halfway" and "added up" are too near each other to tell which one they chose


def _move(name: str, old: float, new: float, other: float) -> str:
    d = new - old
    if abs(d) < STILL:
        return f"{name} stayed at {_pct(new)}"
    way = f"{name} went {'up' if d > 0 else 'down'} from {_pct(old)} to {_pct(new)}"
    if abs(other - old) < STILL:
        return way + ", although both had said nearly the same"
    if (d > 0) != (other > old):
        return way + ", away from the other"
    if (new - other) * (old - other) < 0 and abs(new - other) >= STILL:
        return way + ", past the other’s number"
    return way + (", all the way to the other’s number" if abs(new - other) < STILL else ", towards the other")


def captions(p0: float, a: Sequence[float], b: Sequence[float], end: str) -> list:
    """One caption for the start, the first answers and each exchange. Percent numbers."""
    apart = lambda x, y: "They now say the same" if abs(x - y) < STILL else f"They are {_pct(abs(x - y)).rstrip('%')} points apart"  # noqa: E731
    out = [f"Both start from {_pct(p0)}.", f"Each has read only its own half. {NAMES['A']} says {_pct(a[0])}, {NAMES['B']} says {_pct(b[0])}. {apart(a[0], b[0])}."]
    for i in range(1, len(a)):
        out.append(f"{_move(NAMES['A'], a[i - 1], a[i], b[i - 1])}. {_move(NAMES['B'], b[i - 1], b[i], a[i - 1])}. {apart(a[i], b[i])}.")
    if len(out) > 2:
        out[-1] += {"agreed": " Two points or less counts as agreement, so the talk ends here.", "stuck": " Nobody moves any more, so the talk ends without agreement.",
                    "time": " The time is up, and they still differ."}.get(end, "")
    return out


def verdict(row: dict) -> dict:
    """Which of the two rules this conversation is nearer to, in plain words. Only one question, so it never says more than that."""
    x, moved = row["numbers"], []
    mid, pool, got = (logit(x[k]) for k in ("mid", "pool", "agreed"))
    s = row["shift_a"] * row["shift_b"]
    if abs(pool - mid) < CLOSE:
        kind, text = "same", "Here the two rules give nearly the same number, so this conversation cannot tell them apart."
    else:
        far = abs(got - mid) - abs(got - pool)
        beyond = (got - pool) * (pool - mid) > 0
        short = (got - mid) * (pool - mid) < 0
        kind = "add" if far > 0 else "split"
        text = ("They ended " + ("beyond the number that adding up gives." if kind == "add" and beyond else "nearer to adding up than to halfway." if kind == "add" else
                                 "on the other side of halfway, further from adding up." if short and abs(got - mid) > 0.05 else "nearer to halfway than to adding up."))
    why = ("Both halves pushed the same way, so adding up goes further than either of them." if s > 0 else
           "The two halves pushed in opposite directions, so adding up lets them cancel." if s < 0 else "One half did not move its reader at all.")
    for s_, m, gap in (("A", row["move_a"], row["gap"]), ("B", row["move_b"], -row["gap"])):
        if abs(gap) >= 0.15:
            moved.append({"who": NAMES[s_], "share": m / gap})
    return {"kind": kind, "text": text, "why": why, "moved": moved}


def _game(t: dict, d: Path, row: dict, price: Optional[float], rounds_max: int) -> dict:
    g = game_state(d, rounds_max)
    a, b = ([r[s]["percent"] for r in g["rounds"]] for s in "AB")
    p0 = round(100 * t["start"]["p"], 1)
    item = lambda i: {"claim": i["claim"], "source": i["source"], "date": _day(i["date"]), "url": i["url"] if str(i["url"]).startswith("http") and i["kind"] == "news" else None}  # noqa: E731
    by = {x["id"]: item(x) for x in t["items"]}
    return {"id": t["id"], "short": SHORT.get(t["id"]) or t["question"], "question": t["question"], "rules": t["yes_if"], "deadline": _day(t["deadline"]), "as_of": _day(t["as_of"]),
            "start": {"p": p0, "why": t["start"]["why"]}, "halves": {s: [by[i] for i in t["halves"][s]] for s in "AB"}, "a": a, "b": b,
            "said": {s: [r[s]["reason"] or ("(no readable answer: the last number is kept)" if r[s].get("unreadable") else "(gave no reason)") for r in g["rounds"]] for s in "AB"},
            "numbers": {k: round(100 * v, 1) for k, v in row["numbers"].items()}, "end": row["end"], "captions": captions(p0, a, b, row["end"]), "verdict": verdict(row),
            "again": {s: [round(100 * x, 1) for x in (row["controls"].get(p + "again") or {}).get("throws", [])] for s, p in (("A", "a_"), ("B", ""))},
            "alone": {s: round(100 * row["controls"][p + "alone"]["to"], 1) if p + "alone" in row["controls"] else None for s, p in (("A", "a_"), ("B", ""))},
            "price": None if price is None else round(100 * price, 1)}


def page_data(outs: Sequence) -> dict:
    groups, rows, seen = [], [], set()
    for o in outs:
        o = Path(o)
        rounds_max = rounds_of(o)
        tasks, rep = {t["id"]: t for t in load_tasks(o)}, report(o, rounds_max)
        games = [_game(tasks[r["id"]], o / "games" / r["id"], r, (rep.get("prices") or {}).get(r["id"]), rounds_max) for r in rep["rows"] if r["id"] not in seen]
        seen |= {g["id"] for g in games}
        rep["rows"] = [{k: r[k] for k in ("id", "shift_a", "shift_b", "final", "exchanges", "end", "controls")} for r in rep["rows"]]
        bank = json.loads((o / "tasks.json").read_text(encoding="utf-8")).get("source") not in ("", "folders")
        groups.append({"kind": "test" if bank and rep.get("distance") else "demo", "games": games, "report": rep})
        rows += rep["rows"]
    toys = {k: {"states": ideal.js_states(t["world"]), "true": t["true"]} for k, t in ideal.TOYS.items()}
    return {"names": NAMES, "groups": groups, "toys": toys, "made": f"{datetime.now():%d %B %Y}".lstrip("0")}


def build(outs: Sequence, file) -> dict:
    data = page_data(outs)
    src = (Path(__file__).with_name("page.html")).read_text(encoding="utf-8")
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    text = src.replace("/*IDEAL_JS*/", ideal.IDEAL_JS).replace("{{MADE}}", html.escape(data["made"])).replace("/*DATA*/null", blob)
    Path(file).write_text(text, encoding="utf-8", newline="\n")
    return data
