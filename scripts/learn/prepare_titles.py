"""Step 1 of the "How a model learns" page: collect real question titles for the tiny network.

Reads the titles, and nothing else, from the read-only Kalshi database. No price and no outcome is ever selected.

Left out: every event on the D-54 list, every sealed event, every event of the older Qwen line's TUNE set, everything that
opened on or after 1 December 2026, and sports (D-48). The database is full of ladders ("Gold 15 min · $4,413.75 target",
eight thousand times), so titles that are equal after hiding numbers, months and weekdays count as one pattern, and a pattern
may appear at most twice. One kind of question (a Kalshi series) may give at most 80 titles.

A tenth of the *series* is set aside. The network never sees those titles, and because whole series are set aside, a held-out
title is not simply a seen title with another date.

    python scripts/learn/prepare_titles.py --out E:/priced-in-pc/model_data/learn/titles.json
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
import sqlite3
import unicodedata
from pathlib import Path

from implied.forecaster.exclusions import load_exclusions

DB = "E:/priced-in-pc/kalshi.db"
TUNE_ROWS = "E:/priced-in-pc/priced-in-ddata/runs/distill_data/dataset.jsonl"  # only the split and the event name are read
CUTOFF = 1796083200  # 2026-12-01 00:00 UTC
MAX_LEN, MIN_LEN, PER_PATTERN, PER_SERIES, HELD_OUT_SHARE, SEED = 95, 12, 2, 80, 0.10, 20261223

MONTH = r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)(uary|ruary|ch|il|e|y|ust|t|tember|ober|ember)?\b"
WEEKDAY = r"\b(mon|tues|wednes|thurs|fri|satur|sun)day\b"


def clean(title: str) -> str:
    """Plain characters only, so that the network's alphabet stays small."""
    title = title.split(" — ")[0].replace("**", "")
    for odd, plain in (("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"'), ("–", "-"), ("—", "-"), ("·", "-"), ("\xa0", " ")):
        title = title.replace(odd, plain)
    title = "".join(c for c in unicodedata.normalize("NFKD", title) if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", title).strip()


def pattern(title: str) -> str:
    """The title with its numbers, months and weekdays hidden: the rungs of one ladder share one pattern."""
    t = re.sub(WEEKDAY, "@", re.sub(MONTH, "@", title.lower()))
    return re.sub(r"\d[\d,.]*", "#", t)


def collect(db: str, tune_rows: str) -> tuple[list[dict], dict]:
    listed = load_exclusions()
    tune = set()
    with open(tune_rows, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["split"] == "tune":
                tune.add(row["event_id"])
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    events = con.execute("SELECT event_ticker, series_ticker, title, category, open_time, d32_split FROM kalshi_events").fetchall()
    counts = collections.Counter(events_in_database=len(events))
    kept = {}
    for event, series, title, category, opened, split in events:
        if listed.has_event(event):
            counts["left_out_d54"] += 1
        elif event in tune:
            counts["left_out_tune"] += 1
        elif split == "sealed":
            counts["left_out_sealed"] += 1
        elif opened is None or opened >= CUTOFF:
            counts["left_out_after_1_dec"] += 1
        elif category == "sports":
            counts["left_out_sports"] += 1
        else:
            kept[event] = (series, title, category, opened)
    counts["events_allowed"] = len(kept)

    # An event ("Who will win Ohio?") has a title, and each of its markets has a question of its own ("Will X win Ohio?").
    candidates = [(event, series, clean(title), category) for event, (series, title, category, _) in kept.items()]
    first_question = con.execute("SELECT event_ticker, title, MIN(id) FROM markets WHERE sealed = 0 AND open_time < ? "
                                 "GROUP BY event_ticker", (CUTOFF,))
    for event, title, _ in first_question:
        if event in kept and title:
            candidates.append((event, kept[event][0], clean(title), kept[event][2]))
    counts["titles_and_questions"] = len(candidates)

    rng = random.Random(SEED)
    candidates.sort()
    rng.shuffle(candidates)
    alphabet = collections.Counter(c for _, _, t, _ in candidates for c in set(t))
    seen, per_pattern, per_series, out = set(), collections.Counter(), collections.Counter(), []
    for event, series, title, category in candidates:
        if not MIN_LEN <= len(title) <= MAX_LEN or title.lower() in seen:
            continue
        if any(alphabet[c] < 20 or ord(c) > 126 for c in title):
            continue
        p = pattern(title)
        if per_pattern[p] >= PER_PATTERN or per_series[series] >= PER_SERIES:
            continue
        seen.add(title.lower())
        per_pattern[p] += 1
        per_series[series] += 1
        out.append({"title": title, "series": series, "category": category, "event": event})
    return out, dict(counts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=DB)
    ap.add_argument("--tune-rows", default=TUNE_ROWS)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows, counts = collect(a.db, a.tune_rows)
    series = sorted({r["series"] for r in rows})
    random.Random(SEED + 1).shuffle(series)
    held = set(series[: round(len(series) * HELD_OUT_SHARE)])
    patterns_seen = {pattern(r["title"]) for r in rows if r["series"] not in held}
    train = [r for r in rows if r["series"] not in held]
    held_out = [r for r in rows if r["series"] in held and pattern(r["title"]) not in patterns_seen]
    counts.update(titles_kept=len(rows), train=len(train), held_out=len(held_out), series=len(series),
                  train_characters=sum(len(r["title"]) for r in train), held_out_characters=sum(len(r["title"]) for r in held_out),
                  categories=dict(collections.Counter(r["category"] for r in rows).most_common()))
    chars = sorted({c for r in rows for c in r["title"]})
    data = {"counts": counts, "alphabet": "\n" + "".join(chars), "train": train, "held_out": held_out}
    text = json.dumps(data, ensure_ascii=False, indent=0)
    Path(a.out).write_text(text, encoding="utf-8")
    print(json.dumps(counts, indent=1), len(chars) + 1, "symbols", hashlib.sha256(text.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
