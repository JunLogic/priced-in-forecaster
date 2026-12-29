"""The base-rate service: statistics, as-of cut, own-event handling and the CLI contract (hand-made table, offline)."""

import json
import math

import pytest

from implied.method import cli
from implied.method.schema import BaseRate
from implied.method.signals import base_rate as br

POL, ECO = br.CATEGORIES.index("politics"), br.CATEGORIES.index("economics")
OTHER = br.QUESTION_TYPES.index("other")


def day(iso):
    return br.day_number(br.date.fromisoformat(iso))


def make(events, series=()):
    """events: (venue, event, category index, series index, [[type, horizon, price, day, n, k], ...])"""
    return {"schema": br.SCHEMA, "epoch": "2025-01-01", "data_through": "2026-11-30", "row": "",
            "horizons": list(br.HORIZON_LABELS), "prices": list(br.PRICE_LABELS), "categories": list(br.CATEGORIES),
            "types": list(br.QUESTION_TYPES), "series": list(series),
            "events": [[br.event_hash(v, e), c, s, cells] for v, e, c, s, cells in events]}


def singles(n, yes, cat=POL, when="2026-03-10", horizon=2, price=3, prefix="KXS", series=None):
    return [("kalshi", f"{prefix}{i}-26", cat, series, [[OTHER, horizon, price, day(when), 1, int(i < yes)]])
            for i in range(n)]


def q(table, **kw):
    kw = {"question": "Will the thing happen?", "category": "politics", "horizon_days": 45, **kw}
    return br.query(table=br.Table(table), **kw)


# ------------------------------------------------------------------ statistics
@pytest.mark.parametrize("k,n,lo,hi", [(10, 100, 0.0552, 0.1744), (0, 10, 0.0, 0.2775), (10, 10, 0.7225, 1.0),
                                       (50, 100, 0.4038, 0.5962)])
def test_wilson_known_values(k, n, lo, hi):
    assert br.wilson(k, n) == pytest.approx([lo, hi], abs=5e-5)


def test_wilson_empty():
    assert br.wilson(0, 0) is None


def test_buckets_edges():
    assert [br.horizon_bucket(d) for d in (0, 7, 8, 30, 31, 90, 91, 180, 181, 365, 366)] == [
        0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5]
    assert [br.price_bucket(p) for p in (0.01, 0.05, 0.0999, 0.1, 0.5, 0.95, 0.99)] == [0, 1, 1, 2, 6, 11, 11]
    assert br.price_bucket(0.1 + 0.2) == br.price_bucket(0.3)  # float noise does not move a bucket
    assert len(br.HORIZON_LABELS) == len(br.HORIZON_EDGES) + 1 and len(br.PRICE_LABELS) == len(br.PRICE_EDGES) + 1


def test_event_weighting_by_hand():
    # A 40-rung ladder, 30 YES; 10 one-market events, 1 YES. Markets: 31/50. Events: (0.75 + 1) / 11.
    table = make(singles(10, 1) + [("kalshi", "KXLAD-26", POL, None, [[OTHER, 2, 3, day("2026-03-01"), 25, 25],
                                                                      [OTHER, 2, 5, day("2026-03-02"), 15, 5]])])
    r = q(table)
    assert (r["n"], r["n_yes"], r["n_events"]) == (50, 31, 11)
    assert r["frequency"] == pytest.approx(31 / 50) and r["p0"] == pytest.approx(32 / 52, abs=1e-6)
    assert r["frequency_event_weighted"] == pytest.approx(1.75 / 11, abs=1e-6)
    assert r["p0_event_weighted"] == pytest.approx(2.75 / 13, abs=1e-6)
    assert r["ci95_event_weighted"] == pytest.approx(br.wilson(1.75, 11), abs=1e-6)
    assert any("One event supplies 40 of the 50" in w for w in r["warnings"])
    assert any("differ by more than 0.05" in w for w in r["warnings"])


# ------------------------------------------------------------------ classes and fallback
def test_fallback_chain():
    table = make(singles(25, 5, price=3) + singles(30, 15, horizon=0, prefix="KXH") +
                 singles(40, 20, cat=ECO, prefix="KXE"))
    r = q(table, open_price=0.25)
    assert r["matched"]["class"] == "category politics, 31-90d to the deadline, opening price 0.20-0.30" and r["n"] == 25
    assert [c["class"] for c in r["fallback_chain"]] == [
        "category politics, 31-90d to the deadline, opening price 0.20-0.30", "category politics, opening price 0.20-0.30",
        "all categories, opening price 0.20-0.30", "category politics, 31-90d to the deadline", "category politics",
        "all categories"]
    r = q(table, open_price=0.85)  # no market of that price anywhere -> category x horizon
    assert r["matched"]["class"] == "category politics, 31-90d to the deadline"
    assert [c["status"].split(" (")[0] for c in r["fallback_chain"]] == ["too small"] * 3 + ["used"] + ["not needed"] * 2
    assert q(table, horizon_days=400)["matched"]["class"] == "category politics"
    assert q(table, category="culture")["matched"]["class"] == "all categories" and q(table, category="culture")["n"] == 95
    assert q(table, category=None)["matched"]["class"] == "all categories"


def test_the_price_is_the_last_condition_to_go():
    table = make(singles(30, 3) + singles(30, 29, cat=ECO, price=11, prefix="KXE"))
    r = q(table, open_price=0.97)  # no politics market opened there
    assert r["matched"]["class"] == "all categories, opening price 0.95-1.00" and r["n_yes"] == 29


def test_twenty_rungs_of_one_ladder_are_not_twenty_cases():
    table = make([("kalshi", "KXLAD-26", POL, None, [[OTHER, 2, 3, day("2026-03-01"), 60, 30]])])
    with pytest.raises(br.BaseRateError) as e:
        q(table)
    assert e.value.code == "too_few_cases"


def test_question_type_class_is_narrower_than_the_category():
    t = br.QUESTION_TYPES.index("nomination")
    ev = [("kalshi", f"KXN{i}-26", POL, None, [[t, 2, 3, day("2026-03-01"), 2, 1]]) for i in range(12)]
    r = q(make(ev + singles(30, 3)), question="Who will be the Democratic nominee for governor?")
    assert r["matched"]["question_type"] == "nomination" and r["n"] == 24 and r["frequency"] == 0.5


@pytest.mark.parametrize("text,want", [
    ("What will Trump say during the rally?", "mention"),
    ("Will Trump's approval rating be above 42%?", "approval_rating"),
    ("Who will win the Republican primary in Texas?", "nomination"),
    ("Will the Supreme Court overturn the ruling?", "court"),
    ("Will the Senate confirm the next Fed chair?", "appointment"),
    ("How many Fed rate cuts in 2026?", "rate_decision"),
    ("Will CPI rise more than 0.3% in May?", "data_release"),
    ("Will Pete Hegseth leave office before July?", "departure"),
    ("Will the FDA approve the drug?", "regulatory_approval"),
    ("Will the SAVE Act become law?", "legislation"),
    ("Russia x Ukraine ceasefire by June 30?", "conflict"),
    ("Best AI this week", "ranking"),
    ("Who will win the Ohio governorship?", "election_result"),
    ("Will it be a nice day?", "other")])
def test_question_types(text, want):
    assert br.question_type(text) == want


def test_category_aliases_and_unknown():
    assert br.canonical_category("World") == "geopolitics"
    assert br.canonical_category("Science and Technology") == br.canonical_category("AI") == "science and technology"
    with pytest.raises(br.BaseRateError) as e:
        q(make(singles(30, 3)), category="sports")
    assert e.value.code == "unknown_category" and "politics" in e.value.extra["categories"]


# ------------------------------------------------------------------ as-of
def test_as_of_never_sees_later_markets():
    table = make(singles(30, 3, when="2026-03-10") + singles(30, 30, when="2026-06-20", prefix="KXL"))
    early = q(table, as_of="2026-04-01T00:00:00Z")
    assert (early["n"], early["n_yes"], early["data_through"]) == (30, 3, "2026-03-10")
    assert early["base_rate"]["source_published_at"] == "2026-03-10"  # passes L1's source date check
    assert q(table, as_of="2026-06-20T23:59:59Z")["n"] == 30  # usable from the day after
    assert q(table, as_of="2026-06-21T00:00:00Z")["n"] == 60
    assert q(table)["n"] == 60  # default: now
    with pytest.raises(br.BaseRateError) as e:
        q(table, as_of="2026-03-10T12:00:00Z")
    assert e.value.code == "too_few_cases"


def test_as_of_timezone_and_garbage():
    table = make(singles(30, 3, when="2026-03-10"))
    with pytest.raises(br.BaseRateError):  # 09:00 in Sydney on the 11th is still the 10th in UTC
        q(table, as_of="2026-03-11T09:00:00+11:00")
    with pytest.raises(br.BaseRateError) as e:
        q(table, as_of="last week")
    assert e.value.code == "bad_as_of"


# ------------------------------------------------------------------ the target's own event
def test_own_event_is_subtracted_exactly():
    table = make(singles(24, 4) + [("kalshi", "KXOWN-26DEC", POL, None, [[OTHER, 2, 3, day("2026-03-01"), 6, 6]])])
    assert q(table)["n_yes"] == 10 and any("Own event not checked" in w for w in q(table)["warnings"])
    for name in ("KXOWN-26DEC", "kalshi:KXOWN-26DEC", "kxown-26dec", "KXOWN-26DEC-T4.00"):  # event or market ticker
        r = q(table, exclude_events=[name])
        assert (r["n"], r["n_yes"]) == (24, 4), name
        assert r["excluded_events"] == [{"given": name, "in_table": True, "markets_removed": 6}]
        assert "own event removed" in r["base_rate"]["reference_class"]
    r = q(table, exclude_events=["KXNEW-27"])
    assert r["n"] == 30 and r["excluded_events"][0]["in_table"] is False


def test_refused_when_only_the_own_event_carries_the_class():
    table = make(singles(9, 3) + [("kalshi", "KXOWN-26DEC", POL, None, [[OTHER, 2, 3, day("2026-03-01"), 40, 20]])])
    assert q(table)["n_events"] == 10
    with pytest.raises(br.BaseRateError) as e:
        q(table, exclude_events=["KXOWN-26DEC"])
    assert e.value.code == "too_few_cases" and "own event is removed" in str(e.value)


def test_series_naming_one_event_is_refused_and_one_event_series_is_subtracted():
    table = make(singles(30, 3) + [("kalshi", "KXOWN-26DEC", POL, 0, [[OTHER, 2, 3, day("2026-03-01"), 6, 6]])], ["KXOWN"])
    with pytest.raises(br.BaseRateError) as e:
        q(table, series="KXOWN-26DEC")
    assert e.value.code == "own_event"
    r = q(table, series="KXOWN")
    assert r["n"] == 30 and r["excluded_events"][0]["markets_removed"] == 6


def test_series_class_needs_ten_events():
    nine = singles(9, 9, prefix="KXR", series=0)
    more = nine + [("kalshi", "KXR99-26", POL, 0, [[OTHER, 0, 3, day("2026-03-01"), 20, 0]])]
    base = singles(30, 3)
    assert not q(make(base + nine, ["KXR"]), series="KXR")["matched"]["class"].startswith("series")
    r = q(make(base + more, ["KXR"]), series="kxr")
    assert r["matched"]["class"] == "series KXR" and r["n_events"] == 10
    assert "One event supplies 20 of the 29" in " ".join(r["warnings"])


# ------------------------------------------------------------------ CLI
@pytest.fixture
def table_file(tmp_path):
    p = tmp_path / "table.json"
    p.write_text(json.dumps(make(singles(30, 3))), encoding="utf-8")
    return str(p)


def run(capsys, *argv):
    code = cli.main(["base-rate", *argv])
    return code, json.loads(capsys.readouterr().out)


def test_cli_json_contract(capsys, table_file):
    code, r = run(capsys, "Will the bill pass?", "--category", "Politics", "--horizon-days", "45", "--open-price", "0.25",
                  "--exclude-event", "KXFOO-26", "--as-of", "2026-12-12T00:00:00Z", "--table", table_file)
    assert code == 0
    assert set(r) == {"schema", "question", "as_of", "matched", "p0", "n", "n_yes", "n_events", "frequency", "ci95",
                      "p0_event_weighted", "frequency_event_weighted", "ci95_event_weighted", "data_through",
                      "fallback_chain", "excluded_events", "pilot_refusal", "source", "computation", "base_rate",
                      "warnings", "query", "query_hash"}
    rec = BaseRate.model_validate(r["base_rate"])  # ready to paste into a forecast record
    assert rec.p0 == r["p0"] == pytest.approx(4 / 32) and rec.n == 30 and 0 < rec.p0 < 1 and rec.source
    assert "(3 + 1) / (30 + 2)" in rec.computation
    assert "Selection bias" in r["warnings"][0] and "hidden_price" in r["warnings"][1]
    assert all(math.isfinite(x) for x in r["ci95"])


@pytest.mark.parametrize("argv,code", [
    (["Q?", "--category", "politics"], "usage"),  # no horizon
    (["Q?", "--category", "politics", "--horizon-days", "-3"], "bad_horizon"),
    (["Q?", "--category", "politics", "--horizon-days", "nan"], "bad_horizon"),
    (["Q?", "--category", "politics", "--horizon-days", "5", "--open-price", "1"], "bad_price"),
    (["Q?", "--category", "sports", "--horizon-days", "5"], "unknown_category"),
    ([" ", "--horizon-days", "5"], "no_question"),
    (["Q?", "--horizon-days", "5", "--as-of", "2025-01-02"], "too_few_cases"),
    (["Q?", "--horizon-days", "5", "--nope"], "usage")])
def test_cli_refusals_are_json_with_exit_2(capsys, table_file, argv, code):
    rc, r = run(capsys, *argv, "--table", table_file)
    assert rc == 2 and r["error"]["code"] == code and r["error"]["message"]


def test_cli_missing_table(capsys, tmp_path):
    rc, r = run(capsys, "Q?", "--horizon-days", "5", "--table", str(tmp_path / "none.json"))
    assert rc == 2 and r["error"]["code"] == "no_table"


def test_table_of_another_schema_is_refused():
    with pytest.raises(br.BaseRateError):
        br.Table({**make([]), "schema": "base-rates-v0"})
    with pytest.raises(br.BaseRateError):
        br.Table({**make([]), "types": ["other"]})
