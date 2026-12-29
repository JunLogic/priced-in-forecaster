"""Sports filter, strata, families and question text of the method bank (synthetic rows, offline)."""

import pytest

from implied.method.bank import families, question, sports, strata


# ------------------------------------------------------------------ sports
@pytest.mark.parametrize("row,why", [
    ({"category": "Sports"}, "category"),
    ({"category": "esports"}, "category"),
    ({"category": "politics", "tags": ["Basketball"]}, "tag"),
    ({"category": "politics", "series_ticker": "KXNFLGAME"}, "ticker"),
    ({"category": "politics", "title": "Will Trump attend the Super Bowl in 2027?"}, "keyword:super bowl"),
    ({"category": "world", "event_title": "World Cup 2030 host"}, "keyword:world cup"),
    ({"category": "companies", "yes_sub_title": "Manchester United (Premier League)"}, "keyword:premier league"),
    ({"category": "economics", "title": "Will the NBA sign a new TV deal?"}, "keyword:nba"),
])
def test_sports_detected(row, why):
    assert sports.sports_reason(row) == why and sports.is_sports_row(row)


@pytest.mark.parametrize("row", [
    {"category": "politics", "title": "Will the Senate pass the budget before 2027?"},
    {"category": "economics", "title": "Will CPI exceed 3% in January?", "series_ticker": "KXCPI"},
    {"category": "science and technology", "title": "Will a footballer-shaped asteroid be found?"},  # word boundary
    {"category": "companies", "title": "Will Nvidia's market cap pass $6T?", "series_ticker": "KXNVDA"},
    {"category": "politics", "title": "Will the governor hold a playoffseason rally?"},
])
def test_non_sports_kept(row):
    assert sports.sports_reason(row) is None


# ------------------------------------------------------------------ strata
def row(price=0.5, vol=0.0, oi=0.0, bid=None, ask=None, **kw):
    return {"price": price, "volume": vol, "open_interest": oi, "bid": bid, "ask": ask, **kw}


def test_strata_boundaries():
    L = strata
    assert L.stratum_of(row(vol=L.LIQUID_MIN_VOLUME, oi=L.LIQUID_MIN_OI, bid=0.40, ask=0.43)) == L.LIQUID
    assert L.stratum_of(row(vol=L.LIQUID_MIN_VOLUME, oi=L.LIQUID_MIN_OI, bid=0.40, ask=0.44)) == L.MIDDLE  # 4c spread
    assert L.stratum_of(row(vol=L.LIQUID_MIN_VOLUME, oi=L.LIQUID_MIN_OI - 1, bid=0.40, ask=0.41)) == L.MIDDLE
    assert L.stratum_of(row(vol=L.LIQUID_MIN_VOLUME, oi=L.LIQUID_MIN_OI, bid=None, ask=0.41)) == L.THIN  # one side
    assert L.stratum_of(row(vol=L.THIN_MIN_VOLUME - 1, oi=0, bid=0.4, ask=0.41)) == L.UNTRADED
    assert L.stratum_of(row(vol=L.THIN_MIN_VOLUME, oi=50_000, bid=0.4, ask=0.41)) == L.THIN  # low volume
    assert L.stratum_of(row(vol=30_000, oi=L.THIN_MAX_OI - 1, bid=0.4, ask=0.41)) == L.THIN  # low OI
    assert L.stratum_of(row(vol=30_000, oi=3_000, bid=0.40, ask=0.46)) == L.THIN  # spread 6c > 5c
    assert L.stratum_of(row(vol=30_000, oi=3_000, bid=0.40, ask=0.45)) == L.MIDDLE  # spread exactly 5c
    assert L.stratum_of(row(price=None, vol=1e6, oi=1e6, bid=0.4, ask=0.41)) == L.NO_PRICE
    assert L.stratum_of(row(vol=60_000, oi=6_000, spread=0.02)) == L.LIQUID  # a precomputed spread is used
    assert L.in_band(row(price=0.03)) and L.in_band(row(price=0.97)) and not L.in_band(row(price=0.985))


def test_distribution_quantiles_and_counts():
    rows = [row(vol=v, oi=v / 10, bid=0.4, ask=0.4 + s, event_ticker=f"E{i % 3}", volume_24h=1)
            for i, (v, s) in enumerate([(0, 0.05), (500, 0.04), (5_000, 0.08), (100_000, 0.01), (60_000, 0.02)])]
    d = strata.distribution(rows)
    assert d["n_markets"] == 5 and d["n_events"] == 3
    assert d["volume"]["p50"] == 5_000 and d["volume"]["zero_frac"] == 0.2 and d["spread"]["n"] == 5
    assert d["strata"]["liquid"]["markets"] == 2 and d["strata"]["untraded"]["markets"] == 2
    assert d["strata"]["thin"]["markets"] == 1 and d["thresholds"]["LIQUID_MAX_SPREAD"] == 0.03
    assert strata.distribution([])["n_markets"] == 0


# ------------------------------------------------------------------ families
def m(t, **kw):
    return {"ticker": t, "status": "active", "market_type": "binary", **kw}


def test_family_relations_and_order():
    me = families.family_of({"event_ticker": "E1", "mutually_exclusive": True, "markets": [
        m("E1-B", yes_sub_title="Bob"), m("E1-A", yes_sub_title="alice"), m("E1-C", yes_sub_title="Carol", status="closed")]})
    assert me["relation"] == "mutually_exclusive" and me["members"] == ["E1-A", "E1-B"] and me["family_id"] == "kalshi-family:E1"
    buckets = families.family_of({"event_ticker": "E2", "mutually_exclusive": True, "markets": [
        m("E2-B2", strike_type="between", floor_strike=2, cap_strike=3), m("E2-B1", strike_type="between", floor_strike=1, cap_strike=2)]})
    assert buckets["members"] == ["E2-B1", "E2-B2"] and buckets["strikes"] == {"E2-B1": 1.0, "E2-B2": 2.0}
    above = families.family_of({"event_ticker": "E3", "markets": [
        m("E3-T3", strike_type="greater", floor_strike="3.0"), m("E3-T2", strike_type="greater_or_equal", floor_strike=2),
        m("E3-T25", strike_type="greater", floor_strike=2.5)]})
    assert above["relation"] == "ladder_above" and above["members"] == ["E3-T2", "E3-T25", "E3-T3"]
    below = families.family_of({"event_ticker": "E4", "markets": [
        m("E4-L5", strike_type="less", cap_strike=5), m("E4-L4", strike_type="less_or_equal", cap_strike=4)]})
    assert below["relation"] == "ladder_below" and below["members"] == ["E4-L4", "E4-L5"]
    dates = families.family_of({"event_ticker": "E5", "markets": [
        m("E5-30", yes_sub_title="Before 2030"), m("E5-27J", yes_sub_title="Before Jul 1, 2027"),
        m("E5-28", yes_sub_title="Before 2028", strike_type="custom")]})
    assert dates["relation"] == "ladder_below" and dates["members"] == ["E5-27J", "E5-28", "E5-30"]
    assert dates["strikes"]["E5-27J"] == "2027-07-01"
    other = families.family_of({"event_ticker": "E6", "markets": [
        m("E6-X", strike_type="custom", yes_sub_title="Ramp"), m("E6-Y", strike_type="greater", floor_strike=1)]})
    assert other["relation"] == "other" and other["members"] == ["E6-X", "E6-Y"] and other["strikes"] == {}
    assert families.family_of({"event_ticker": "E7", "markets": [m("E7-A")]}) is None
    assert families.family_of({"event_ticker": "E8", "markets": [m("E8-A"), m("E8-B", market_type="scalar")]}) is None
    fams = families.families_of({"E3": {"markets": above and [m("A", strike_type="greater", floor_strike=1),
                                                             m("B", strike_type="greater", floor_strike=2)]},
                                 "E7": {"markets": [m("C")]}})
    assert set(fams) == {"E3"} and fams["E3"]["event_ticker"] == "E3"


@pytest.mark.parametrize("label,cap", [
    ("Before 2027", "2027-01-01"), ("Before Jan 9, 2027", "2027-01-09"), ("before March 2027", "2027-03-01"),
    ("By Dec 31, 2026", "2027-01-01"), ("By 2027", "2028-01-01"), ("By Dec 2026", "2027-01-01"),
    ("Before Dec 31", None), ("Before the 2027-28 season", None), ("Alice", None), ("Before Foo 1, 2027", None)])
def test_date_cap(label, cap):
    assert families.date_cap(label) == cap


# ------------------------------------------------------------------ question text
def qrow(**kw):
    base = {"market_title": "Will the treaty be signed before 2028?", "title": "Will the treaty be signed before 2028?",
            "yes_sub_title": "", "rules_primary": "If the treaty is signed before Jan 1, 2028, then the market resolves to Yes.",
            "rules_secondary": "Signing by proxy counts. A signature later withdrawn still counts.",
            "close_time": 1830297600, "expiration_time": 1830902400, "open_time": 1790000000,
            "event_ticker": "KXPOLW-28", "can_close_early": True, "early_close_condition": "Closes when signed.",
            "event_title": "Treaty", "settlement_sources": [{"name": "Reuters", "url": "https://www.reuters.com"},
                                                            {"name": "official sources", "url": "https://kalshi.com/"},
                                                            {"name": "", "url": "https://x.org"}]}
    base.update(kw)
    return base


def test_question_fields():
    q = question.build_question(qrow())
    assert q["text"] == "Will the treaty be signed before 2028?"
    assert q["resolution_criteria"].startswith("If the treaty is signed")
    assert q["edge_cases"][:2] == ["Signing by proxy counts.", "A signature later withdrawn still counts."]
    assert q["edge_cases"][2] == "Early close: Closes when signed."
    assert q["edge_cases"][3].startswith("Trading closes at 2028-") and "expires" in q["edge_cases"][3]
    assert q["deadline"] and q["deadline_source"].startswith("wording:")
    assert q["settlement_sources"] == [{"name": "Reuters", "url": "https://www.reuters.com"},
                                       {"name": "official sources", "url": None}]  # kalshi link and nameless dropped
    assert q["close_time"] == "2028-01-01T00:00:00Z"


def test_question_sub_title_and_close_time_fallback():
    q = question.build_question(qrow(market_title="Who will win the award?", title="Who will win the award? — Alice",
                                     yes_sub_title="Alice", rules_primary="If Alice wins the award, then Yes.",
                                     rules_secondary="", can_close_early=False, event_ticker="KXAWARD"))
    assert q["text"] == 'Who will win the award? (this market\'s YES outcome: "Alice")'
    assert q["edge_cases"] == ["Trading closes at 2028-01-01T00:00:00Z; the market expires (is settled) by "
                               "2028-01-08T00:00:00Z at the latest."]
    assert q["deadline_source"] in ("close_time",) or q["deadline_source"].startswith("wording:")
    q2 = question.build_question(qrow(market_title="Alice?", title="Alice?", rules_primary="Yes if Alice.",
                                      rules_secondary="", event_ticker="KXA", close_time=1830297600))
    assert q2["deadline_source"] == "close_time" and q2["deadline"] == "2028-01-01"


def test_market_site_urls():
    assert question.is_market_site_url("https://kalshi.com/markets/kxpolw")
    assert question.is_market_site_url("https://www.polymarket.com/event/x")
    assert not question.is_market_site_url("https://www.reuters.com/kalshi.com-story")
    assert question.split_sentences("One. Two? 3 items. ") == ["One.", "Two?", "3 items."]


def test_question_text_for_bare_rung_titles_and_yes_labels():
    q = question.build_question(qrow(market_title="Above $1.12 million", title="Above $1.12 million",
                                     event_title="San Diego median home price in December 2026"))
    assert q["text"] == "San Diego median home price in December 2026: Above $1.12 million"
    q = question.build_question(qrow(market_title="Will France enact its budget?", yes_sub_title="Yes"))
    assert q["text"] == "Will France enact its budget?"
    assert question.deadline_of(qrow())[1].startswith("wording:")
