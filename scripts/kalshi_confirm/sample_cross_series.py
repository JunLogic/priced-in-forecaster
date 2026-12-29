"""A seeded sample of candidate pairs the Kalshi structure rules leave unlabelled, for the cross-series hand check.

    python scripts/kalshi_confirm/sample_cross_series.py --rows rows.txt --sample sample.json
    python scripts/kalshi_confirm/sample_cross_series.py --sample sample.json --judgements j.tsv --csv out.csv

Population: the eligible targets of ``structure_coverage.py`` (as-of 1 Sep to 23 Nov), the candidate list of each
(``build_context``, k = 20 plus siblings, at one eligible as-of drawn with the seed) and, of those rows, the ones
``kalshi_structure.label`` calls no answer key. ``--rows`` gets tickers, titles and rules text only: no price and
nothing about how a market ended. ``--judgements`` is a tab-separated file of ``n, 0|1, reason``; 1 means the pair
is EQUIVALENT or BOUND (D-50: exclusive and implication pairs count) and spans two series. Read-only, no network.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
from pathlib import Path

from implied.data.kalshi_world import load_kalshi_world
from implied.data.models import from_ts
from implied.forecaster import kalshi_structure as ks
from implied.forecaster.tasks import ForecastTask, build_context

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from structure_coverage import DEFAULT_DB, FIRST, K, LAST, eligible_days  # noqa: E402

SEED, ROWS = 540, 200
JUDGED_BY = "hand judgements by the same Claude session that wrote the code — not independent, not human"
FIELDS = ("n", "as_of", "target_id", "clue_id", "same_series", "target_title", "clue_title", "judgement", "reason",
          "judged_by")


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score interval for ``k`` of ``n``."""
    p, d = k / n, 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return mid - half, mid + half


def draw(world, days: dict[str, list[int]], seed: int = SEED, rows: int = ROWS) -> tuple[list[dict], dict]:
    rng = random.Random(seed)
    pool, seen = [], 0
    for mid in sorted(days):
        t = rng.choice(days[mid])
        for c in build_context(world, ForecastTask("t", mid, t, 7, "masked", "siblings"), k=K).candidates:
            seen += 1
            if ks.label(world, mid, c.market_id, t)[0] is None:
                pool.append((t, mid, c.market_id))
    sample = []
    for n, (t, target, clue) in enumerate(rng.sample(pool, rows), 1):
        a, b = world.markets[target], world.markets[clue]
        sample.append({"n": n, "as_of": from_ts(t)[:10], "target_id": target, "clue_id": clue,
                       "same_series": a.raw["series_ticker"] == b.raw["series_ticker"],
                       "target_title": a.title, "clue_title": b.title,
                       "target_rules": " ".join(a.rules.split()), "clue_rules": " ".join(b.rules.split())})
    frame = {"eligible_targets": len(days), "candidate_rows": seen, "unlabelled_rows": len(pool), "seed": seed}
    return sample, frame


def write_csv(sample: list[dict], judgements: str, out: str) -> None:
    marks = {}
    for line in Path(judgements).read_text(encoding="utf-8").splitlines():
        if line.strip():
            n, key, reason = line.split("\t")
            marks[int(n)] = (int(key), reason.strip())
    if sorted(marks) != [r["n"] for r in sample]:
        raise ValueError("one judgement per sampled row is needed")
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, FIELDS, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in sample:
            key, reason = marks[r["n"]]
            if key and r["same_series"]:
                raise ValueError(f"row {r['n']} is within one series, not a cross-series key")
            w.writerow({**r, "judgement": "CROSS_SERIES_ANSWER_KEY" if key else "NOT", "reason": reason,
                        "judged_by": JUDGED_BY})
    k, n = sum(key for key, _ in marks.values()), len(sample)
    lo, hi = wilson(k, n)
    print(f"{k}/{n} = {k / n:.2%}, Wilson 95% [{lo:.2%}, {hi:.2%}]")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--sample", required=True, help="the sample as JSON: written unless --judgements is given")
    ap.add_argument("--rows", help="also write the rows as text to judge")
    ap.add_argument("--judgements")
    ap.add_argument("--csv")
    args = ap.parse_args()
    if args.judgements:
        write_csv(json.loads(Path(args.sample).read_text(encoding="utf-8")), args.judgements, args.csv)
        return
    world = load_kalshi_world(args.db, window=(FIRST, LAST))
    sample, frame = draw(world, eligible_days(world))
    Path(args.sample).write_text(json.dumps(sample, indent=1), encoding="utf-8")
    if args.rows:
        text = [f"=== {r['n']}  (as of {r['as_of']}{', same series' if r['same_series'] else ''})\n"
                f"  T {r['target_id'][7:]}\n      {r['target_title']}\n      {r['target_rules'][:330]}\n"
                f"  C {r['clue_id'][7:]}\n      {r['clue_title']}\n      {r['clue_rules'][:330]}" for r in sample]
        Path(args.rows).write_text("\n".join(text) + "\n", encoding="utf-8")
    print(frame, "same series:", sum(r["same_series"] for r in sample))


if __name__ == "__main__":
    main()
