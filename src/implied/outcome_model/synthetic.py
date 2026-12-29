"""Made-up rows in the dataset's format, for tests and speed measurements. The outcomes are drawn from a hidden chance, so a
method that works must find some signal. Nothing here comes from a real market."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import random
from pathlib import Path

from .data import SPLITS, hash_int

__all__ = ["make_split", "write_dataset"]

TOPICS = ("politics", "elections", "economics", "science and technology", "markets", "weather")
FILLER = ("The market resolves to Yes if the stated condition is met by the date in the question, as reported by the named source. "
          "If the source is not available, the market follows the rules of the exchange. ")


def make_split(split: str, events: int, seed: int = 0, long: bool = True) -> tuple:
    """(rows, labels, yardstick). ``long``: prompts of a realistic length (about 700 to 1,100 tokens)."""
    rng = random.Random(f"{split}|{seed}")
    lo, hi, _ = SPLITS[split]
    rows, labels, yard = [], [], []
    for e in range(events):
        topic = rng.choice(TOPICS)
        chance = min(max(rng.betavariate(0.8, 1.2), 0.03), 0.97)
        y = int(rng.random() < chance)
        deadline = lo + dt.timedelta(days=rng.randint(40, max((hi - lo).days, 41)))
        n = rng.randint(1, 3)
        share = sum(rng.random() < chance for _ in range(6)) / 6
        rate = min(max(chance + rng.gauss(0, 0.15), 0.05), 0.95)
        for h in sorted(rng.sample(range(1, 39), n)):
            as_of = deadline - dt.timedelta(days=h)
            mid = f"kalshi:KXSYN{split.upper()}-{e:04d}-T1"
            rid = f"outcome-v1:{mid}:{as_of}"
            question = f"Will the made-up {topic} index number {e} rise more than {rng.randint(1, 9) / 10}% this month?"
            words = "strong" if chance > 0.5 else "weak"
            plain = (f"DATE: {as_of}\nQUESTION: {question}\nRULES: {(FILLER * (3 if long else 1))[:600]}\n"
                     f"DEADLINE: {deadline} ({h} days left)")
            block = ("\n\nIN PLAIN WORDS\n- This resolves YES if the result is above the line.\n"
                     f"- Of the last 6 results, {round(share * 6)} would have resolved YES.")
            rates = f"\n\nSTARTING RATE\n- Similar questions ({topic}): {rate:.0%} YES ({rng.randint(20, 300)} questions)."
            related = "\n\nRELATED MARKETS (prices of other questions on this date)\n" + "\n".join(
                f"- {min(max(chance + rng.gauss(0, .1), .02), .98):.0%}: Will another made-up {topic} figure number {i} beat its line in the "
                f"month after this one, as first published?" for i in range(5 if long else 1))
            news = "\n\nHEADLINES (first seen before this date)\n" + "\n".join(
                f"- {as_of - dt.timedelta(days=i + 1)}: Analysts see {words} {topic} figures as the month ends, survey of forty offices "
                f"says, part {i}" for i in range(5 if long else 1))
            rows.append({
                "row_id": rid, "venue": "kalshi", "market_id": mid, "event_id": f"KXSYN{split.upper()}-{e:04d}", "series": "KXSYN",
                "cluster_id": f"{split}-c{e // 2}", "split": split, "topic": topic, "primary": 0, "as_of": str(as_of),
                "deadline": str(deadline), "horizon_days": h, "horizon_bucket": "1-7" if h < 8 else "8-30" if h < 31 else "31-60",
                "question": question, "rules_short": "", "facts": {}, "text_block": block, "text_rate": rates, "text_related": related,
                "text_news": news, "prompt": plain + block + rates + related + news, "prompt_nonews": plain + block + rates + related,
                "prompt_plain": plain + related + news,
                "features": {"topic_rate_logit": math.log(rate / (1 - rate)), "series_rate_logit": 0.0, "has_series_rate": 0,
                             "share_yes": share, "has_history": 1, "log_days_left": math.log(h)},
                "weight": 1 / n})
            labels.append({"row_id": rid, "outcome": y, "settled_ts": int(dt.datetime.combine(
                deadline, dt.time(12), dt.timezone.utc).timestamp()), **({"p7": round(chance, 2) if h > 7 else None} if split == "train" else {})})
            yard.append({"row_id": rid, "own_price": round(chance, 2), "source": "synthetic", "ts": 0})
    best: dict = {}
    for r in rows:
        if r["event_id"] not in best or hash_int("primary", r["row_id"]) < hash_int("primary", best[r["event_id"]]["row_id"]):
            best[r["event_id"]] = r
    for r in best.values():
        r["primary"] = 1
    for r in rows:
        r["n_chars"] = len(r["prompt"])
    return tuple(sorted(x, key=lambda r: r["row_id"]) for x in (rows, labels, yard))


def write_dataset(folder, sizes=(300, 100, 120), seed: int = 0, long: bool = True) -> Path:
    """A whole made-up dataset with manifest, the locked folder included."""
    folder = Path(folder)
    (folder / "test_LOCKED").mkdir(parents=True, exist_ok=True)
    hashes = {}

    def put(name, rows):
        text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()
        (folder / name).write_bytes(text)
        hashes[name] = hashlib.sha256(text).hexdigest()

    for split, n in zip(("train", "tune", "test"), sizes):
        rows, labels, yard = make_split(split, n, seed, long)
        where = "test_LOCKED/" if split == "test" else ""
        put(f"rows_{split}.jsonl", rows)
        put(f"{where}labels_{split}.jsonl", labels)
        put(f"{where}yardstick_{split}.jsonl", yard)
    (folder / "manifest.json").write_text(json.dumps({"synthetic": True, "headlines": True, "files_sha256": hashes}, indent=1), encoding="utf-8")
    return folder
