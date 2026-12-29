"""Q6 counts on TRAIN DATES ONLY: non-sports 'listing-day' cases and resolved non-sports markets.

    .venv/Scripts/python scripts/audit/q6_counts.py

Train dates (D-32): as-of 2025-07-01 .. 2026-08-24, truth through 2026-08-31.
- Listing-day case: a non-sports market m whose FIRST priced timestamp falls on a train as-of date and whose event (series)
  already had at least one OTHER priced market that was still open at that moment (first_ts < first_ts(m) <= last_ts and
  close_time > first_ts(m)). Only timestamps are read (PriceCache first_ts / last_ts); no price values.
- Resolved market: `outcome IS NOT NULL` (PRESENCE only: the SQL returns ids, the outcome value is never read) with
  COALESCE(resolve_time, close_time) inside the train window. Outcomes are used nowhere else in the audit.
"""
from __future__ import annotations

import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_common import DB_PATH, EVAL, check_db, load_train, open_world, out_json  # noqa: E402

import numpy as np  # noqa: E402

from implied.forecaster.splits import is_sports  # noqa: E402

DAY = 86400
ts = lambda s: int(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp())  # noqa: E731
A0, A1, TRUTH_END = ts("2025-07-01"), ts("2026-08-24") + DAY - 1, ts("2026-08-31") + DAY - 1


def main() -> None:
    before = check_db()
    w = open_world()
    ns = {m.id: m for m in w.markets.values() if not is_sports(m)}
    by_series = defaultdict(list)
    for mid, m in ns.items():
        if m.series and w.cache.first_ts(mid) is not None:
            by_series[m.series].append(mid)
    cases, ev_cases, with_ge2_prior = [], Counter(), 0
    for ser, ids in by_series.items():
        for mid in ids:
            f = w.cache.first_ts(mid)
            if not (A0 <= f <= A1):
                continue
            prior = [o for o in ids if o != mid and w.cache.first_ts(o) < f <= w.cache.last_ts(o) and (ns[o].close_time or 2**62) > f]
            if prior:
                strict = [o for o in prior if w.cache.first_ts(o) <= f - DAY]  # earlier sibling priced >= 1 day before (not the same batch)
                cases.append((mid, ser, f, len(prior), w.cache.last_ts(mid) >= f + 5 * DAY, (ns[mid].close_time or 2**62) > f + 7 * DAY, len(strict)))
                ev_cases[ser] += 1
                with_ge2_prior += len(prior) >= 2
    n_markets_listed = sum(1 for mid in ns if w.cache.first_ts(mid) is not None and A0 <= w.cache.first_ts(mid) <= A1)
    # train tasks: age of the target at the as-of date (timestamps only)
    tasks = load_train()
    age = np.array([(t.as_of - w.cache.first_ts(t.target_id)) / DAY for t in tasks])
    # resolved (presence only) non-sports markets with resolve/close time in the train window
    cur = w.store.conn.execute("SELECT id FROM markets WHERE outcome IS NOT NULL AND COALESCE(resolve_time, close_time) BETWEEN ? AND ?",
                               (A0, TRUTH_END))
    res_ids = [r[0] for r in cur.fetchall() if r[0] in ns]
    with_hist = [m for m in res_ids if w.cache.first_ts(m) is not None]
    hist7 = [m for m in with_hist if (w.cache.last_ts(m) - w.cache.first_ts(m)) >= 7 * DAY]
    res_ev = Counter(ns[m].series for m in with_hist if ns[m].series)
    month = Counter(datetime.fromtimestamp(ns[m].resolve_time or ns[m].close_time, tz=timezone.utc).strftime("%Y-%m") for m in res_ids)
    out = {"label": "TRAIN DATES ONLY (as-of 2025-07-01..2026-08-24, truth through 2026-08-31). Non-sports by splits.is_sports.",
           "non_sports_markets_in_db_with_prices": len([m for m in ns if w.cache.first_ts(m) is not None]),
           "non_sports_markets_first_priced_in_train_window": n_markets_listed,
           "listing_day_cases_strict_not_same_batch": {
               "count": int(sum(c[6] > 0 for c in cases)), "events": len({c[1] for c in cases if c[6] > 0}),
               "distinct_event_listing_days": len({(c[1], c[2] // DAY) for c in cases if c[6] > 0}),
               "cases_target_priced_for_>=5_more_days_and_closes_>7d_later": int(sum(c[6] > 0 and c[4] and c[5] for c in cases)),
               "definition": "as listing_day_cases, but the earlier priced sibling must have been first priced >= 1 day BEFORE the new market "
                             "(drops markets listed in the same batch as their siblings)"},
           "listing_day_cases": {"count": len(cases), "events": len(ev_cases), "note": "LOOSE: includes same-batch listings (a sibling priced seconds earlier)",
                                 "cases_with_>=2_priced_siblings_already": int(with_ge2_prior),
                                 "cases_target_priced_for_>=5_more_days": int(sum(c[4] for c in cases)),
                                 "cases_target_closes_>7d_after_listing": int(sum(c[5] for c in cases)),
                                 "cases_both_conditions": int(sum(c[4] and c[5] for c in cases)),
                                 "top_events": ev_cases.most_common(8),
                                 "definition": "a non-sports market first priced on a train as-of date in an event that already had >=1 other priced, open market"},
           "train_tasks_target_age_days_at_asof": {"min": float(age.min()), "p1": float(np.percentile(age, 1)), "p5": float(np.percentile(age, 5)),
                                                   "median": float(np.median(age)), "tasks_age_lt_1d": int((age < 1).sum()),
                                                   "tasks_age_lt_3d": int((age < 3).sum()), "tasks_age_lt_14d": int((age < 14).sum()),
                                                   "tasks_age_lt_14d_share": float((age < 14).mean())},
           "resolved_non_sports": {"count_outcome_present_resolve_or_close_in_window": len(res_ids), "with_price_history": len(with_hist),
                                   "with_price_history_>=7d": len(hist7), "distinct_events_with_price_history": len(res_ev),
                                   "by_month_of_resolve_or_close": dict(sorted(month.items())),
                                   "note": "outcome PRESENCE only (id query); no outcome value was read"}}
    out["pm_db_sha256_before"], out["pm_db_sha256_after"] = before, check_db()
    out_json(EVAL / "q6_counts.json", out)
    import json
    print(json.dumps({k: v for k, v in out.items() if k != "resolved_non_sports"}, indent=1))
    print(out["resolved_non_sports"]["count_outcome_present_resolve_or_close_in_window"], out["resolved_non_sports"]["with_price_history"], out["resolved_non_sports"]["with_price_history_>=7d"], out["resolved_non_sports"]["distinct_events_with_price_history"])


if __name__ == "__main__":
    main()
