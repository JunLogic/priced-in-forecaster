"""F1 step 1 input: dump the Kalshi eligible target pool (kalshi-confirm code, read-only) to JSON.

    git archive origin/kalshi-confirm src scripts/kalshi_confirm scripts/feasibility scripts/label_bakeoff | tar -x -C <dir>
    python -I scripts/feeds/kalshi_eligible.py <exported kalshi-confirm tree> <kalshi.db> <out.json>
Only listing-time metadata and as-of days are written. No outcome, no price.
"""
import json
import os
import sys

root, db, out = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, os.path.join(root, "src"))
sys.path.insert(0, os.path.join(root, "scripts", "feasibility"))
sys.path.insert(0, os.path.join(root, "scripts", "kalshi_confirm"))

import structure_coverage as sc  # noqa: E402
from implied.data.kalshi_world import load_kalshi_world  # noqa: E402
from implied.data.models import to_ts  # noqa: E402

assert os.path.abspath(sys.modules["implied"].__file__).startswith(os.path.abspath(root)), sys.modules["implied"].__file__
world = load_kalshi_world(db, window=(sc.FIRST, sc.LAST))
days = sc.eligible_days(world)
rows = []
for mid in sorted(days):
    m = world.markets[mid]
    raw = m.raw or {}
    dl = world.deadline(mid, to_ts(sc.LAST))
    rows.append({
        "id": mid, "title": m.title, "rules": m.rules, "category": m.category, "event_ticker": m.series,
        "series_ticker": raw.get("series_ticker"), "event_title": raw.get("event_title"),
        "yes_sub_title": raw.get("yes_sub_title"), "strike_type": raw.get("strike_type"),
        "floor_strike": raw.get("floor_strike"), "cap_strike": raw.get("cap_strike"),
        "kalshi_category": raw.get("kalshi_category"),
        "deadline": None if dl is None else str(dl[0]) if isinstance(dl, tuple) else str(getattr(dl, "date", dl)),
        "days": days[mid],
    })
print(len(rows), "targets;", len({r["event_ticker"] for r in rows}), "events;", sum(len(r["days"]) for r in rows), "market-days")
with open(out, "w", encoding="utf-8") as f:
    json.dump(rows, f)
