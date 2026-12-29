"""Write ``adjudicate.csv`` (UTF-8 with BOM) for the human adjudicator.

    python scripts/label_bakeoff/adjudicate.py
    python scripts/label_bakeoff/adjudicate.py --merge <labels.csv>   # copy the adjudicator's labels into the sheet

Two referees: every disagreement (a missing or invalid label counts as one) plus 50 random agreed pairs, marked in
``spot_check``. If the GPT referee did not finish: 100 random pairs plus every pair where Opus confidence < 0.7.
Rows are shuffled with a fixed seed. A file that already holds any ARJUN_LABEL is never overwritten.
"""

from __future__ import annotations

import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake_common import LABELS, OUT, SAMPLE, SEED, read_json  # noqa: E402
from metrics import load_all, provisional_truth, referee_mode  # noqa: E402

COLUMNS = ("pair_id", "target_title", "target_rules", "candidate_title", "candidate_rules", "event_context",
           "opus_label", "opus_reason", "gpt_label", "gpt_reason", "spot_check", "ARJUN_LABEL", "ARJUN_NOTE")
N_SPOT, N_FALLBACK, LOW_CONFIDENCE = 50, 100, 0.7


def cut(s: str, n: int) -> str:
    s = " ".join(s.split())
    return s if len(s) <= n else s[:n - 1] + "…"


def event_context(target: dict, pair: dict) -> str:
    def one(x):
        others = x["event_others"]
        return f"'{x['event_title']}'" + (f" ({len(others)} other markets: {cut('; '.join(others), 220)})"
                                          if others else " (no other markets)")

    if pair["same_event"]:
        return "SAME EVENT " + one(target["text"])
    return f"TARGET EVENT {one(target['text'])} || CANDIDATE EVENT {one(pair['text'])}"


def select(sample: dict, labels: dict, seed: int = SEED) -> list:
    """[(pair, spot_check)] in the shuffled order of the file."""
    rng = np.random.default_rng(seed)
    pairs = sample["pairs"]
    if referee_mode(sample, labels) == "two-referee":
        agreed = provisional_truth(sample, labels)
        dis = [(p, 0) for p in pairs if p["pair_id"] not in agreed]
        pool = [p for p in pairs if p["pair_id"] in agreed]
        spot = [(pool[i], 1) for i in rng.choice(len(pool), size=min(N_SPOT, len(pool)), replace=False)]
        chosen = dis + spot
    else:
        pick = {pairs[i]["pair_id"] for i in rng.choice(len(pairs), size=min(N_FALLBACK, len(pairs)), replace=False)}
        low = {p["pair_id"] for p in pairs
               if (e := labels["opus"].get(p["pair_id"])) is None or e["label"] not in LABELS
               or e["confidence"] < LOW_CONFIDENCE}
        chosen = [(p, int(p["pair_id"] in pick)) for p in pairs if p["pair_id"] in pick | low]
    return [chosen[i] for i in rng.permutation(len(chosen))]


def rows_for(sample: dict, labels: dict) -> list:
    targets = {t["key"]: t for t in sample["targets"]}
    out = []
    for p, spot in select(sample, labels):
        t = targets[p["target"]]
        o = labels["opus"].get(p["pair_id"], {"label": "MISSING", "reason": ""})
        g = labels["sol"].get(p["pair_id"], {"label": "MISSING", "reason": ""})
        out.append({"pair_id": p["pair_id"], "target_title": t["text"]["title"],
                    "target_rules": cut(t["text"]["rules"], 300), "candidate_title": p["text"]["title"],
                    "candidate_rules": cut(p["text"]["rules"], 300), "event_context": event_context(t, p),
                    "opus_label": o["label"], "opus_reason": o["reason"], "gpt_label": g["label"],
                    "gpt_reason": g["reason"], "spot_check": spot, "ARJUN_LABEL": "", "ARJUN_NOTE": ""})
    return out


def write(path: str, rows: list) -> None:
    if os.path.exists(path):
        with open(path, encoding="utf-8-sig", errors="replace", newline="") as f:
            if any((r.get("ARJUN_LABEL") or "").strip() for r in csv.DictReader(f)):
                sys.exit(f"STOP: {path} already holds adjudication labels; not overwriting")
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)


def companion(sample: dict, ids: list) -> str:
    """Read-only companion to the CSV: the full labeller text of each row, in file order. The CSV cuts rules at 300
    characters, which often drops the date window a dispute turns on. No referee label is repeated here."""
    targets = {t["key"]: t for t in sample["targets"]}
    pairs = {p["pair_id"]: p for p in sample["pairs"]}
    out = ["# Full text of the adjudication rows (same order as adjudicate.csv). Fill labels in the CSV, not here.\n"]
    for n, i in enumerate(ids, start=1):
        p = pairs[i]
        out.append(f"## {n}. {i}\n")
        for head, x in (("TARGET", targets[p["target"]]["text"]), ("CANDIDATE", p["text"])):
            others = "; ".join(x["event_others"]) or "(none)"
            out.append(f"**{head}: {x['title']}** (listed {x['open_date']})\n\nEvent: {x['event_title']}. "
                       f"Other markets: {others}\n\n```\n{x['rules']}\n```\n")
    return "\n".join(out)


def write_companion(sample: dict) -> str:
    with open(os.path.join(OUT, "adjudicate.csv"), encoding="utf-8-sig", errors="replace", newline="") as f:
        ids = [r["pair_id"] for r in csv.DictReader(f)]
    path = os.path.join(OUT, "adjudicate_full_text.md")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(companion(sample, ids))
    return path


def merge(path: str, labels_path: str) -> dict:
    """Copy the adjudicator's labels file (pair_id, ARJUN_LABEL, ARJUN_FIRST_LABEL, ARJUN_NOTE) into the sheet by
    pair_id. Every row of the sheet must be present exactly once with valid labels, and nothing else may change; a
    sheet that already holds a different label is never overwritten."""
    def read(p):
        with open(p, encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    rows, mine = read(path), read(labels_path)
    ids = [r["pair_id"].strip() for r in mine]
    want = [r["pair_id"] for r in rows]
    problems = [f"duplicate {i}" for i in sorted({i for i in ids if ids.count(i) > 1})]
    problems += [f"missing {i}" for i in sorted(set(want) - set(ids))]
    problems += [f"unknown {i}" for i in sorted(set(ids) - set(want))]
    by = {r["pair_id"].strip(): r for r in mine}
    for i in sorted(set(want) & set(by)):
        for c in ("ARJUN_LABEL", "ARJUN_FIRST_LABEL"):
            if (by[i].get(c) or "").strip().upper() not in LABELS:
                problems.append(f"{i} {c} = {by[i].get(c) or '(blank)'}")
    if problems:
        sys.exit(f"STOP: {len(problems)} problems in {labels_path}: {problems[:30]}")
    for r in rows:
        m = by[r["pair_id"]]
        new = m["ARJUN_LABEL"].strip().upper()
        old = (r.get("ARJUN_LABEL") or "").strip().upper()
        if old and old != new:
            sys.exit(f"STOP: {path} already holds {old} for {r['pair_id']}, the labels file says {new}")
        r.update(ARJUN_LABEL=new, ARJUN_FIRST_LABEL=m["ARJUN_FIRST_LABEL"].strip().upper(),
                 ARJUN_NOTE=m.get("ARJUN_NOTE") or "")
    cols = list(COLUMNS)
    cols.insert(cols.index("ARJUN_LABEL") + 1, "ARJUN_FIRST_LABEL")
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    return {"rows": len(rows), "first_differs": sum(r["ARJUN_LABEL"] != r["ARJUN_FIRST_LABEL"] for r in rows)}


def main() -> None:
    sample = read_json(SAMPLE)
    if "--merge" in sys.argv:
        print(merge(os.path.join(OUT, "adjudicate.csv"), sys.argv[sys.argv.index("--merge") + 1]))
        return
    if "--companion" in sys.argv:  # only reads adjudicate.csv, which may be open for adjudication
        print(write_companion(sample))
        return
    labels, _ = load_all(sample)
    rows = rows_for(sample, labels)
    path = os.path.join(OUT, "adjudicate.csv")
    write(path, rows)
    write_companion(sample)
    spot = sum(r["spot_check"] for r in rows)
    print(f"{referee_mode(sample, labels)}: {len(rows)} rows ({spot} spot checks, {len(rows) - spot} other) -> {path}")


if __name__ == "__main__":
    main()
