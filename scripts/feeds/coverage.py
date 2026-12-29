"""F1 step 6: how many dev tasks and Kalshi eligible targets had at least one usable feed at their as-of times.

    python -I scripts/feeds/coverage.py --kalshi kalshi_eligible.json

Reads ``feeds.db`` (read-only), ``eval/feeds/target_classes.csv``, the frozen dev set's task ids and the eligible
pool written by ``kalshi_eligible.py``. "Usable" is ``implied.feeds.thresholds.usable``: readable at the as-of and
recent enough for the series' frequency. Also runs the ladder helper over every eligible Kalshi market-day that has
a numeric strike, as a smoke test. Writes ``eval/feeds/coverage.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from implied.data.models import to_ts  # noqa: E402
from implied.feeds.classify import classify, load_mapping  # noqa: E402
from implied.feeds.store import FeedStore, FeedView  # noqa: E402
from implied.feeds.thresholds import ladder_distances, usable  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=r"E:\priced-in-pc\feeds.db")
    ap.add_argument("--kalshi", required=True)
    ap.add_argument("--out", default=str(ROOT / "eval/feeds/coverage.json"))
    args = ap.parse_args()
    store, mapping = FeedStore.open(args.db), load_mapping()
    with open(ROOT / "eval/feeds/target_classes.csv", encoding="utf-8") as f:
        targets = {(r["pool"], r["market_id"]): r for r in csv.DictReader(f)}
    dev = json.loads((ROOT / "eval/signal_test/prompt_dev_set.json").read_text(encoding="utf-8"))
    pool = {r["id"]: r for r in json.loads(Path(args.kalshi).read_text(encoding="utf-8"))}

    @cache
    def is_usable(series: str, t: int) -> bool:
        return usable(FeedView(store, t), series, mapping) is not None

    as_of_days = defaultdict(list)  # (pool, market) -> as-of timestamps
    for task in dev["task_ids"]:
        market, day, _ = task[len("masked:"):].rsplit(":", 2)
        as_of_days["dev", market].append(to_ts(day))
    for market, r in pool.items():
        as_of_days["kalshi", market] = r["days"]
    if set(as_of_days) != set(targets):
        raise SystemExit("target_classes.csv does not match the dev set and the eligible pool")

    result = {"feeds_meta": dict(store.conn.execute("SELECT key, value FROM meta"))}
    per_series = defaultdict(Counter)
    for name in ("dev", "kalshi"):
        counts = defaultdict(Counter)
        events = defaultdict(lambda: defaultdict(set))
        for key, row in targets.items():
            if key[0] != name:
                continue
            series, days = row["series"].split(), as_of_days[key]
            hits = 0
            for t in days:
                got = [is_usable(s, t) for s in series]
                hits += any(got)
                for s, ok in zip(series, got):
                    per_series[s][f"{name}_asked"] += 1
                    per_series[s][f"{name}_usable"] += ok
            for c in (row["class"], "all"):
                counts[c].update(targets=1, targets_mapped=bool(series), targets_usable=bool(hits),
                                 targets_usable_proxy=bool(hits) and row["proxy"] == "1",
                                 asofs=len(days), asofs_usable=hits)
                events[c]["all"].add(row["event"])
                if hits:
                    events[c]["usable"].add(row["event"])
        result[name] = {c: {**counts[c], "events": len(events[c]["all"]), "events_usable": len(events[c]["usable"])}
                        for c in mapping["classes"] + ["all"] if counts[c]["targets"]}

    ladder = Counter()
    for market, r in pool.items():
        underlying = classify("kalshi", r["title"], r["rules"], r["series_ticker"])
        strikes = [k for k in (r["floor_strike"], r["cap_strike"]) if k is not None]
        if underlying.ladder_series is None:
            continue
        ladder["targets_with_ladder_series"] += 1
        if not strikes or not r["deadline"]:
            ladder["targets_without_numeric_strike_or_deadline"] += 1
            continue
        computed = in_sigma = False
        for t in r["days"]:
            out = ladder_distances(FeedView(store, t), underlying, strikes, r["deadline"][:10], mapping)
            ladder["asofs"] += 1
            if out:
                ladder["asofs_with_distance"] += 1
                computed = True
                if out[0].sigma_units is not None:
                    ladder["asofs_with_sigma_units"] += 1
                    in_sigma = True
        ladder["targets_with_distance"] += computed
        ladder["targets_with_sigma_units"] += in_sigma
    result["ladder_helper_kalshi"] = dict(ladder)
    result["series"] = {s: dict(c) for s, c in sorted(per_series.items())}
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    for name, unit in (("dev", "tasks"), ("kalshi", "market-days")):
        print(f"\n### {name}\n| class | targets | mapped | with a usable feed | of which proxy | {unit} | with a usable "
              "feed | events with a usable feed |\n|---|---:|---:|---:|---:|---:|---:|---:|")
        for c, v in result[name].items():
            print(f"| {c} | {v['targets']:,} | {v['targets_mapped']:,} | {v['targets_usable']:,} "
                  f"({100 * v['targets_usable'] / v['targets']:.1f}%) | {v['targets_usable_proxy']:,} | {v['asofs']:,} "
                  f"| {v['asofs_usable']:,} ({100 * v['asofs_usable'] / v['asofs']:.1f}%) | "
                  f"{v['events_usable']:,} of {v['events']:,} |")
    print("\nladder helper:", json.dumps(result["ladder_helper_kalshi"]))
    print("\nseries: usable / asked")
    for s, c in result["series"].items():
        print(f"  {s:34s} " + "  ".join(f"{n} {c[n + '_usable']}/{c[n + '_asked']}" for n in ("dev", "kalshi")
                                        if c.get(n + "_asked")))


if __name__ == "__main__":
    main()
