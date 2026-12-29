"""Take one immutable snapshot of open non-sports markets (Kalshi, Polymarket) into live.db.

    python scripts/live/snapshot.py [--venues kalshi,polymarket] [--db E:\\priced-in-pc\\live.db]

Public market data only (no key, no account), a polite request rate, a generic User-Agent. Raw responses go to
``live_raw/<snapshot_id>/`` with SHA-256 hashes in the snapshot row. A snapshot is never updated. Does not open pm.db,
kalshi.db or feeds.db and calls no model.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]

import implied  # noqa: E402
from implied.live import LIVE_DB, LIVE_RAW, collect, db  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--venues", default="kalshi,polymarket")
    ap.add_argument("--db", default=LIVE_DB)
    ap.add_argument("--raw-root", default=LIVE_RAW)
    ap.add_argument("--max-pages-kalshi", type=int)
    ap.add_argument("--max-pages-polymarket", type=int)
    args = ap.parse_args(argv)
    assert Path(implied.__file__).resolve().is_relative_to(ROOT), implied.__file__
    mp = {k: v for k, v in (("kalshi", args.max_pages_kalshi), ("polymarket", args.max_pages_polymarket)) if v}
    con = db.connect(args.db)
    snap, rows = collect.take_snapshot(args.raw_root, venues=tuple(args.venues.split(",")), max_pages=mp)
    if not rows:
        print("STOP: no market was collected from any venue; nothing is written to live.db "
              f"(raw files stay in {args.raw_root}\\{snap['snapshot_id']}). Venues: {snap['venues']}")
        return 2
    db.write_snapshot(con, snap, rows)
    sizes = {p.name: p.stat().st_size for p in (Path(args.raw_root) / snap["snapshot_id"]).iterdir()}
    print(json.dumps({"snapshot_id": snap["snapshot_id"], "markets": len(rows), "venues": json.loads(snap["venues"]),
                      "manifest_sha256": snap["manifest_sha256"], "raw_files": len(sizes),
                      "raw_bytes": sum(sizes.values())}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
