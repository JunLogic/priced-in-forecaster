"""Write the t+7 price resolutions for a bank's forecast tasks (input to `score --mode forecast --resolutions`).

The scorer has no fetcher of its own for price_t_plus_7, so this helper takes, for each forecast task, the price of the
last hourly Kalshi candle ending at or before the task's due time (as_of + 7 days), with the same D-49 price rule and
the same gentle pacing as the bank's stale anchors (implied.method.bank.kalshi_live.anchor_prices with k = 0). It
refuses to run before every due time has passed. One public, unauthenticated request per market.

Usage (on or after the due time printed by --dry-run):
  python eval/method_smoke/t7_resolutions.py --bank <bank> --out <resolutions.jsonl> [--records <batch>/records.jsonl] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from implied.method.bank import kalshi_live  # noqa: E402
from implied.method.bank.tasks import read_targets  # noqa: E402


def _ts(iso: str) -> int:
    return int(datetime.strptime(iso, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--records", help="only the tasks that have a record in this records.jsonl (default: all)")
    ap.add_argument("--dry-run", action="store_true", help="list the tasks and due times; no request")
    a = ap.parse_args(argv)
    keep = None
    if a.records:
        keep = {json.loads(x)["record_id"].split("|")[0]
                for x in Path(a.records).read_text(encoding="utf-8").splitlines() if x.strip()}
    todo = []
    for t in read_targets(a.bank):
        if keep is not None and t["task_id"] not in keep:
            continue
        spec = next((s for s in t.get("targets") or [] if s["kind"] == "price_t_plus_7"), None)
        if t.get("mode") == "forecast" and spec:
            todo.append((t, spec["due_utc"]))
    now = int(time.time())
    late = max((_ts(d) for _, d in todo), default=0)
    for t, d in todo:
        print(f"{t['task_id']}  due {d}")
    if a.dry_run:
        return 0
    if not todo:
        print("no forecast tasks with a t+7 target", file=sys.stderr)
        return 1
    if now < late + 600:
        print(f"refused: the last due time {datetime.fromtimestamp(late, timezone.utc):%Y-%m-%dT%H:%M:%SZ} plus "
              f"10 minutes has not passed", file=sys.stderr)
        return 2
    fetch = kalshi_live.make_fetcher()
    out = []
    for t, d in todo:
        row = {"series_ticker": t["series_ticker"], "ticker": t["ticker"]}
        got = kalshi_live.anchor_prices(fetch, row, _ts(d), ks=(0,))
        p = got.get(0)
        if p is None:
            print(f"no candle within 24 h before {d}: {t['ticker']}", file=sys.stderr)
            continue
        out.append({"task_id": t["task_id"], "kind": "price_t_plus_7", "value": p["price"],
                    "resolved_at": d, "candle_ts": p["ts"], "price_source": p["source"],
                    "raw_sha256": p["raw_sha256"]})
    Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in out), encoding="utf-8")
    print(f"wrote {len(out)} of {len(todo)} resolutions to {a.out}")
    return 0 if len(out) == len(todo) else 1


if __name__ == "__main__":
    raise SystemExit(main())
