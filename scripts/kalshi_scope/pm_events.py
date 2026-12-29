"""Read pm.db (read-only, by full path) into a per-event table for twin matching and date ranges.

Never copies, moves or modifies pm.db. Writes CACHE_DIR/_parsed/pm_events.json (titles, tags, dates only).
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
from implied.data.models import Market  # noqa: E402
from implied.forecaster.splits import is_sports  # noqa: E402

PM_DB = r"E:\priced-in-pc\pm.db"
OUT = r"E:\priced-in-pc\kalshi_scope_cache\_parsed\pm_events.json"


def main():
    con = sqlite3.connect("file:" + PM_DB.replace("\\", "/") + "?mode=ro", uri=True)
    rows = con.execute("SELECT id, title, category, series, open_time, close_time, resolve_time, outcome, raw "
                       "FROM markets").fetchall()
    pr = dict((r[0], (r[1], r[2])) for r in con.execute("SELECT market_id, MIN(ts), MAX(ts) FROM prices GROUP BY market_id"))
    ev = defaultdict(lambda: {"markets": 0, "titles": [], "open": None, "close": None, "p_first": None,
                              "p_last": None, "sports": False, "resolved": 0})
    for mid, title, cat, series, o, c, rt, out, raw in rows:
        r = json.loads(raw or "{}")
        m = Market(id=mid, venue="polymarket", title=title or "", category=cat or "", raw=r)
        e = ev[series]
        e["event_title"] = (r.get("event_title") or "").strip()
        e["tags"] = r.get("tags") or []
        e["category"] = cat or ""
        e["markets"] += 1
        e["resolved"] += out is not None
        if len(e["titles"]) < 8:
            e["titles"].append(title)
        e["sports"] = e["sports"] or is_sports(m)
        for k, v, f in (("open", o, min), ("close", c, max)):
            if v is not None:
                e[k] = v if e[k] is None else f(e[k], v)
        if mid in pr:
            a, b = pr[mid]
            e["p_first"] = a if e["p_first"] is None else min(e["p_first"], a)
            e["p_last"] = b if e["p_last"] is None else max(e["p_last"], b)
    con.close()
    out = [{"slug": k, **v} for k, v in sorted(ev.items())]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f)
    ns = [e for e in out if not e["sports"]]
    print(f"pm.db events {len(out)}; non-sports {len(ns)}; sports {len(out) - len(ns)}")


if __name__ == "__main__":
    main()
