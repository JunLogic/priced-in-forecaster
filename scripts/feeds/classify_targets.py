"""F1 step 1: classify every dev-set and Kalshi eligible target by the underlying it needs.

    python -I scripts/feeds/classify_targets.py --kalshi kalshi_eligible.json --out eval/feeds/target_classes.csv

The Kalshi pool is the file written by ``scripts/feeds/kalshi_eligible.py`` (kalshi-confirm code, read-only).
``pm.db`` is opened read-only; only ids, titles and rules of the dev-set targets are read.
"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from implied.feeds.classify import classify, load_mapping  # noqa: E402

FIELDS = ["pool", "market_id", "event", "tasks", "class", "subtype", "rule_id", "series", "ladder_series", "proxy",
          "reason", "title"]


def dev_targets(pm_db: str) -> list[dict]:
    dev = json.loads((ROOT / "eval/signal_test/prompt_dev_set.json").read_text(encoding="utf-8"))
    tasks = Counter(t[len("masked:"):].rsplit(":", 2)[0] for t in dev["task_ids"])
    con = sqlite3.connect(f"file:{Path(pm_db).as_posix()}?mode=ro&immutable=1", uri=True)
    out = []
    for mid in sorted(tasks):
        title, rules, series = con.execute("select title, rules, series from markets where id=?", (mid,)).fetchone()
        out.append({"pool": "dev", "market_id": mid, "venue": "polymarket", "title": title, "rules": rules,
                    "series_ticker": None, "event": series, "tasks": tasks[mid]})
    con.close()
    return out


def kalshi_targets(path: str) -> list[dict]:
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    return [{"pool": "kalshi", "market_id": r["id"], "venue": "kalshi", "title": r["title"], "rules": r["rules"],
             "series_ticker": r["series_ticker"], "event": r["event_ticker"], "tasks": len(r["days"])} for r in rows]


def apply(targets: list[dict]) -> list[dict]:
    out = []
    for t in targets:
        u = classify(t["venue"], t["title"], t["rules"], t["series_ticker"])
        out.append({"pool": t["pool"], "market_id": t["market_id"], "event": t["event"], "tasks": t["tasks"],
                    "class": u.cls, "subtype": u.subtype, "rule_id": u.rule_id, "series": " ".join(u.series),
                    "ladder_series": u.ladder_series or "", "proxy": int(u.proxy), "reason": u.reason,
                    "title": " ".join(t["title"].split())})
    return out


def summarise(rows: list[dict]) -> str:
    classes = load_mapping()["classes"]
    lines = []
    for pool in ("dev", "kalshi"):
        sel = [r for r in rows if r["pool"] == pool]
        if not sel:
            continue
        by = defaultdict(list)
        for r in sel:
            by[r["class"]].append(r)
        lines += [f"\n{pool}: {len(sel)} targets, {sum(r['tasks'] for r in sel)} "
                  f"{'tasks' if pool == 'dev' else 'eligible market-days'}, {len({r['event'] for r in sel})} events",
                  "| class | targets | tasks or market-days | events | targets with a mapped series | of which proxy |",
                  "|---|---:|---:|---:|---:|---:|"]
        for c in classes + ["all"]:
            g = sel if c == "all" else by.get(c, [])
            mapped = [r for r in g if r["series"]]
            lines.append(f"| {c} | {len(g)} | {sum(r['tasks'] for r in g)} | {len({r['event'] for r in g})} | "
                         f"{len(mapped)} | {sum(r['proxy'] for r in mapped)} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pm-db", default=r"E:\priced-in-pc\pm.db")
    ap.add_argument("--kalshi", required=True)
    ap.add_argument("--out", default=str(ROOT / "eval/feeds/target_classes.csv"))
    args = ap.parse_args()
    rows = apply(dev_targets(args.pm_db) + kalshi_targets(args.kalshi))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(summarise(rows))


if __name__ == "__main__":
    main()
