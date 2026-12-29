"""Puts our line, the market's line and the outcome together.

    python -m implied.method.replay.score --answers FOLDER/answers_<model>.jsonl --stage jumps      # picks the biggest jumps, writes FOLDER/jumps.json
    python -m implied.method.replay.score --answers FOLDER/answers_<model>.jsonl --stage results    # writes eval/time_machine/results.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Optional

from .inputs import OUT

JUMPS = 3


def read_jsonl(path) -> list[dict]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").split("\n"):
        try:
            out.append(json.loads(line))
        except ValueError:                    # an empty line, or one that was cut off
            continue
    return out


def group(answers: list, part: str, kind: Optional[str] = None) -> dict:
    """{row id: [answers]} of one part, without failed ones; the last answer to the same key counts."""
    last = {(a["key"], a["sha"]): a for a in answers if a["part"] == part and a.get("kind") == kind and "p" in a}
    out = defaultdict(list)
    for a in sorted(last.values(), key=lambda a: a["seed"]):
        out[a["id"]].append(a)
    return dict(out)


def middle(answers: list) -> float:
    return round(median(a["p"] for a in answers), 4)


def percentile(xs: list, q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else 0.0


def spread(main: dict, again: dict) -> dict:
    """How far two medians of the same prompt lie apart, with other seeds."""
    d = [abs(middle(main[i]) - middle(again[i])) for i in again if i in main]
    return {"dates": len(d), "mean": round(mean(d), 4) if d else None, "p90": round(percentile(d, 0.9), 4) if d else None, "largest": round(max(d), 4) if d else None}


def votes(answers: list, n_headlines: int) -> dict:
    """{headline number: {"up", "down", "first"}}: how many of the answers used it, in which direction, and named it first. Numbers that do not exist are dropped."""
    out: dict = defaultdict(Counter)
    for a in answers:
        used = [(n, d) for n, d in a["used"] if 1 <= n <= n_headlines]
        for k, (n, d) in enumerate(dict(used).items()):
            out[n][d] += 1
            out[n]["first"] += k == 0
    return {n: {"up": c["up"], "down": c["down"], "first": c["first"]} for n, c in sorted(out.items())}


def pick_jumps(rows: list, main: dict, noise: float) -> list[dict]:
    """Per question the biggest changes from one Monday to the next that are larger than ``noise`` and have a named headline, and a control: a headline that no answer named."""
    by = defaultdict(list)
    for r in rows:
        by[r["event_id"]].append(r)
    out = []
    for e, rs in by.items():
        found = []
        for a, b in zip(rs, rs[1:]):
            if a["id"] not in main or b["id"] not in main:
                continue
            v = votes(main[b["id"]], len(b["facts"]["news"]))
            move = middle(main[b["id"]]) - middle(main[a["id"]])
            if abs(move) <= noise or not v:
                continue
            named = min(v, key=lambda n: (-v[n]["first"], -(v[n]["up"] + v[n]["down"]), n))
            free = [n for n in range(1, len(b["facts"]["news"]) + 1) if n not in v]
            control = min(free, key=lambda n: hashlib.sha256(f"control|{b['id']}|{n}".encode()).hexdigest()) if free else None
            new = b["facts"]["news"][named - 1]["url"] not in {x["url"] for x in a["facts"]["news"]}
            found.append({"event_id": e, "id": b["id"], "before": a["id"], "move": round(move, 4), "named": named, "control": control, "named_is_new": new})
        out += sorted(found, key=lambda j: (-abs(j["move"]), j["id"]))[:JUMPS]
    return out


def tested(j: dict, main: dict, without: dict, control: dict) -> dict:
    """The jump again without the named headline, and without the control headline."""
    p, before = middle(main[j["id"]]), middle(main[j["before"]])
    out = {**j, "p": p, "p_before": before}
    for name, got in (("without_named", without), ("without_control", control)):
        if j["id"] in got:
            x = middle(got[j["id"]])
            out[name] = x
            out[name + "_share_gone"] = round((p - x) / (p - before), 3)
    return out


def crossed(line: list, outcome: int) -> Optional[int]:
    """The first position from which the line stays on the right side of 50%."""
    at = None
    for k, p in enumerate(line):
        if p is None:
            continue
        right = p > 0.5 if outcome else p < 0.5
        at = (k if at is None else at) if right else None
    return at


def starting_rate(row: dict) -> float:
    s = row["facts"]["starting_rate"]
    return (s["series"] or s["topic"])["rate"]


def errors(lines: dict, outcome: int) -> dict:
    """Average distance (points) and Brier score of each line, over the dates on which all lines have a value."""
    ok = [k for k in range(len(lines["ours"])) if all(x[k] is not None for x in lines.values())]
    return {"dates": len(ok), **{name: {"distance": round(mean(abs(x[k] - outcome) for k in ok), 4), "brier": round(mean((x[k] - outcome) ** 2 for k in ok), 4)} for name, x in lines.items()}}


def results(rows: list, answers: list, line: dict, ends: dict, jumps: list) -> dict:
    main = group(answers, "main")
    by = defaultdict(list)
    for r in rows:
        by[r["event_id"]].append(r)
    noise = spread(main, group(answers, "again"))
    questions = []
    for e, rs in by.items():
        ours = [middle(main[r["id"]]) if r["id"] in main else None for r in rs]
        lines = {"ours": ours, "market": line[e], "starting_rate": [round(starting_rate(r), 4) for r in rs]}
        y = ends[e]["outcome"]
        q = {"event_id": e, "question": rs[0]["question"], "rules": rs[0]["rules_short"], "deadline": rs[0]["deadline"], "outcome": y, "settled": ends[e]["settled"],
             "dates": [r["as_of"] for r in rs], **lines, "low": [min(a["p"] for a in main[r["id"]]) if r["id"] in main else None for r in rs],
             "high": [max(a["p"] for a in main[r["id"]]) if r["id"] in main else None for r in rs],
             "news": [[{**x, **votes(main.get(r["id"], []), len(r["facts"]["news"])).get(n, {"up": 0, "down": 0, "first": 0})} for n, x in enumerate(r["facts"]["news"], 1)] for r in rs],
             "related": [[{"question": x["question"], "price": x["price"]} for x in r["facts"]["related"]] for r in rs],
             "reasoning": [min(main[r["id"]], key=lambda a: (abs(a["p"] - middle(main[r["id"]])), a["seed"]))["reasoning"] if r["id"] in main else None for r in rs],
             "jumps": [tested(j, main, group(answers, "without", "named"), group(answers, "without", "control")) for j in jumps if j["event_id"] == e]}
        if y is not None:
            q["errors"] = errors(lines, y)
            both = [(a, b) for a, b in zip(ours, line[e]) if a is not None and b is not None]
            q["closer"] = {"ours": sum(abs(a - y) < abs(b - y) - 0.005 for a, b in both), "market": sum(abs(b - y) < abs(a - y) - 0.005 for a, b in both), "dates": len(both)}
            q["right_side_from"] = {"ours": crossed(ours, y), "market": crossed(line[e], y)}
        questions.append(q)
    done = [q for q in questions if q["outcome"] is not None]
    table = {name: {m: round(mean(q["errors"][name][m] for q in done), 4) for m in ("distance", "brier")} for name in ("ours", "market", "starting_rate")}
    asked = [a for a in answers if a["part"] != "speed"]
    return {"model": answers[0]["model"], "samples": max(len(v) for v in main.values()), "forecasts": len(main), "answers": len(asked), "failed_answers": sum("error" in a for a in asked),
            "run_to_run": noise, "average": table, "resolved": len(done), "questions": questions}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--answers", required=True)
    ap.add_argument("--stage", required=True, choices=("jumps", "results"))
    a = ap.parse_args(argv)
    rows, answers, folder = read_jsonl(OUT / "inputs.jsonl"), read_jsonl(a.answers), Path(a.answers).parent
    if a.stage == "jumps":
        got = group(answers, "main")
        noise = spread(got, group(answers, "again"))
        jumps = pick_jumps(rows, got, noise["p90"] or 0.0)
        (folder / "jumps.json").write_text(json.dumps(jumps, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps({"run_to_run": noise, "jumps": len(jumps), "by_question": Counter(j["event_id"] for j in jumps)}, indent=1))
        return 0
    side = {n: json.loads((OUT / f"{n}.json").read_text(encoding="utf-8")) for n in ("market_line", "outcomes")}
    jumps = json.loads((folder / "jumps.json").read_text(encoding="utf-8"))
    r = results(rows, answers, side["market_line"], side["outcomes"], jumps)
    (OUT / "results.json").write_text(json.dumps(r, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in r.items() if k != "questions"}, indent=1))
    for q in r["questions"]:
        print(q["event_id"], q["outcome"], q.get("errors"), q.get("closer"), [(j["id"][-10:], j["move"], j.get("without_named_share_gone"), j.get("without_control_share_gone")) for j in q["jumps"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
