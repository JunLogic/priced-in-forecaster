"""WS-4c coherence-scan: ladder and partition violations on quotes (default) or mids, on fixture snapshots."""

from __future__ import annotations

from implied.method.harness import coherence
from implied.method.harness.snapshot import Snapshot

AS_OF = 1797531196


def _row(ticker, ev, price, bid, ask, strike=None, me=False):
    return {"ticker": ticker, "event_ticker": ev, "series_ticker": ev.split("-")[0], "price": price, "bid": bid,
            "ask": ask, "volume_24h": 10.0, "updated_time": AS_OF - 60, "floor_strike": strike,
            "strike_type": "greater" if strike is not None else "custom", "mutually_exclusive": me}


def _event(ev, rows, me=False, title="t"):
    return {"event_ticker": ev, "title": title, "category": "economics", "mutually_exclusive": me,
            "markets": [{"ticker": r["ticker"], "status": "active", "market_type": "binary",
                         "strike_type": r["strike_type"], "floor_strike": r["floor_strike"], "cap_strike": None,
                         "yes_sub_title": r["ticker"], "title": r["ticker"]} for r in rows]}


def _snap(groups):
    rows, events = [], {}
    for ev, rs, me in groups:
        rows += rs
        events[ev] = _event(ev, rs, me)
    return Snapshot(rows, events, AS_OF, "fixture")


def test_ladder_crossing_quotes_is_a_violation_and_mid_only_is_not():
    ev = "KXL-1"
    crossed = [_row("KXL-1-T1", ev, 0.50, 0.48, 0.52, 1.0), _row("KXL-1-T2", ev, 0.60, 0.56, 0.64, 2.0)]
    ev2 = "KXL-2"  # mids out of order by 5c but the quotes overlap: only --basis mid flags it
    wide = [_row("KXL-2-T1", ev2, 0.40, 0.20, 0.60, 1.0), _row("KXL-2-T2", ev2, 0.45, 0.25, 0.65, 2.0)]
    snap = _snap([(ev, crossed, False), (ev2, wide, False)])
    q = coherence.scan(snap)
    assert q["families_scanned"]["ladder_above"] == 2
    assert [i["event_ticker"] for i in q["items"]] == ["KXL-1"]
    it = q["items"][0]
    assert it["quote_gap"] == 0.04 and it["gap"] == 0.04 and it["violating_pairs"] == 1
    assert it["should_be_higher"]["ticker"] == "KXL-1-T1" and it["should_be_lower"]["ticker"] == "KXL-1-T2"
    m = coherence.scan(snap, basis="mid")
    assert {i["event_ticker"] for i in m["items"]} == {"KXL-1", "KXL-2"}


def test_partition_sum_of_bids_above_one_and_under_one_reported_apart():
    over = [_row(f"KXP-1-{c}", "KXP-1", p, p - 0.01, p + 0.01, me=True) for c, p in (("A", 0.55), ("B", 0.50))]
    under = [_row(f"KXP-2-{c}", "KXP-2", p, p - 0.01, p + 0.01, me=True) for c, p in (("A", 0.30), ("B", 0.20))]
    fine = [_row(f"KXP-3-{c}", "KXP-3", p, p - 0.02, p + 0.02, me=True) for c, p in (("A", 0.60), ("B", 0.40))]
    snap = _snap([("KXP-1", over, True), ("KXP-2", under, True), ("KXP-3", fine, True)])
    r = coherence.scan(snap)
    assert r["violations"] == 1 and r["items"][0]["event_ticker"] == "KXP-1"
    assert r["items"][0]["kind"] == "sum_above_1" and r["items"][0]["sum_bid"] == 1.03
    assert r["under_1_if_exhaustive"] == 1 and r["under_1_items"][0]["event_ticker"] == "KXP-2"
    assert "not arbitrage" in r["note"]


def test_unpriced_or_single_member_events_are_skipped():
    rs = [_row("KXS-1-T1", "KXS-1", 0.5, 0.49, 0.51, 1.0), _row("KXS-1-T2", "KXS-1", None, None, None, 2.0)]
    r = coherence.scan(_snap([("KXS-1", rs, False)]))
    assert r["families_scanned"]["ladder_above"] == 0 and r["violations"] == 0
