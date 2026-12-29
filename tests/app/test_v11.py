import pytest

from implied.app.calibration import fit_padding
from implied.app.data import MarketData
from implied.app.pipeline import HEURISTIC_WARNING, Pipeline, recompute
from implied.app.schemas import EditPatch
from implied.data.models import Market, PricePoint, to_ts

from .helpers import DAY, make_store

AS_OF = to_ts("2026-10-15")


def pipeline(tmp_path, contracts, **options):
    markets, prices = [], []
    for mid, title, event, price in contracts:
        markets.append(Market(mid, "polymarket", title, series=event, raw={"negRisk": event == "buckets"},
                              open_time=AS_OF - DAY, close_time=AS_OF + 90 * DAY))
        prices.append(PricePoint(mid, AS_OF - DAY, price))
    path = make_store(tmp_path / "snapshot.db", markets, prices)
    return Pipeline(MarketData(path), **options)


def test_tweet_buckets_use_the_partition_and_never_copy_a_sibling(tmp_path):
    title = "Will Elon Musk post {} tweets from October 15 to October 22, 2026?"
    app = pipeline(tmp_path, [
        ("left", title.format("0–199"), "buckets", 0.20),
        ("right", title.format("580+"), "buckets", 0.08),
        ("other_week", title.format("200-579").replace("October", "November"), "different", 0.90),
    ])
    answer = app.ask(title.format("200-579"), AS_OF)
    assert (answer.case, answer.candidates[0].family) == ("structural", "partition")
    assert answer.p == pytest.approx(0.72)
    assert {r.market_id for r in answer.inputs if r.role == "used"} == {"left", "right"}
    assert not any(r.relation == "exact" for r in answer.inputs)
    assert any("only missing outcome" in w for w in answer.warnings)

    direct_bucket = app.ask(title.format("580+"), AS_OF)
    assert direct_bucket.candidates[0].family == "partition"
    assert not any(r.relation == "exact" for r in direct_bucket.inputs)
    assert direct_bucket.p == pytest.approx(0.08)


def test_currency_ranges_reject_overlapping_buckets(tmp_path):
    title = "Will Example's IPO valuation be between {} and {} at market close?"
    app = pipeline(tmp_path, [
        ("left", title.format("$1.25T", "$1.5T"), "buckets", 0.20),
        ("right", title.format("$1.75T", "$2T"), "buckets", 0.30),
    ])
    assert app.ask(title.format("$1,500B", "$1.75T"), AS_OF).p == pytest.approx(0.50)
    answer = app.ask(title.format("$1.4T", "$1.75T"), AS_OF)
    assert answer.case == "no_basis" and answer.p is None


@pytest.mark.parametrize(("verb", "direction", "prices"), [
    ("reaches", "decreasing", (0.7, 0.3)), ("dips to", "increasing", (0.3, 0.7)),
])
def test_monthly_threshold_ladders_share_a_month_and_direction(tmp_path, verb, direction, prices):
    title = "Bitcoin {} ${} in {}?"
    app = pipeline(tmp_path, [
        ("low", title.format(verb, "70,000", "November"), "btc", prices[0]),
        ("high", title.format(verb, "90,000", "November"), "btc", prices[1]),
        ("other_month", title.format(verb, "80,000", "December"), "btc", 0.97),
        ("opposite", title.format("falls to" if verb == "reaches" else "reaches", "80,000", "November"), "btc", 0.99),
    ])
    answer = app.ask(title.format(verb, "80k", "November"), AS_OF)
    assert answer.p == pytest.approx(0.5)
    assert answer.candidates[0].meta["direction"] == direction
    assert {r.market_id for r in answer.inputs if r.role == "used"} == {"low", "high"}


def test_relative_threshold_and_exact_numeric_guard(tmp_path):
    app = pipeline(tmp_path, [
        ("low", "Opensea FDV above $1B one day after launch?", "fdv", 0.80),
        ("high", "Opensea FDV above $3B one day after launch?", "fdv", 0.20),
        ("other_period", "Opensea FDV above $2B one week after launch?", "fdv", 0.99),
        ("count", "Will the party hold exactly 49 seats after the election?", "seats", 0.64),
    ])
    answer = app.ask("Opensea FDV above $2B 1 day after launch?", AS_OF)
    assert answer.p == pytest.approx(0.5)
    assert {r.market_id for r in answer.inputs if r.role == "used"} == {"low", "high"}
    for question in ("Opensea FDV above $2M one day after launch?",
                     "Will the party hold exactly 48 seats after the election?"):
        assert not any(r.relation == "exact" for r in app.ask(question, AS_OF).inputs)


def test_fallback_has_distinct_case_and_uses_only_visible_prices(tmp_path):
    app = pipeline(tmp_path, [
        ("visible", "Opensea FDV above $3B one day after launch?", "fdv", 0.27),
        ("hidden", "Opensea FDV above $2B one day after launch?", "fdv", 0.90),
    ])
    question = "Opensea FDV above $2B one day after launch?"
    hidden = frozenset({"hidden"})
    assert app.ask(question, AS_OF, hidden=hidden, allow_fallback=False).p is None
    answer = app.ask(question, AS_OF, hidden=hidden)
    assert answer.case == "fallback" and HEURISTIC_WARNING in answer.warnings
    assert answer.p == pytest.approx(0.27)
    assert {r.market_id for r in answer.inputs if r.role == "used"} == {"visible"}
    patched = recompute(answer, EditPatch(ops=[{"op": "set_price", "market_id": "visible", "value": 0.35}]))
    assert patched.case == "fallback" and patched.warnings.count(HEURISTIC_WARNING) == 1


def test_calibration_fits_error_outside_spread_and_widens_with_clipping(tmp_path):
    rows = [{"truth": truth, "systems": {"app": {"range": [0.25, 0.5]}}}
            for truth in (0.125, 0.4, 0.75)]
    padding, n, rank = fit_padding(rows)
    assert (padding, n, rank) == (0.25, 3, 3)
    app = pipeline(tmp_path, [("win", "Will Xylophone win?", "x", 0.10)], reconstruction_padding=padding)
    answer = app.ask("Will Xylophone win?", AS_OF)
    assert answer.p == pytest.approx(0.10)
    assert answer.range == (0, 0.37)
    assert answer.bounds is None


def test_synthetic_fresh_eval_scores_both_cohorts_and_arms(tmp_path):
    from implied.app.evaluate import COHORTS, evaluate_cli

    t = to_ts("2026-11-14")
    markets = [
        Market("early", "polymarket", "Will the old treaty pass?", series="continuing",
               open_time=t - 20 * DAY, close_time=t + 30 * DAY),
        Market("later_rung", "polymarket", "Will the revised treaty pass?", series="continuing",
               open_time=t - DAY, close_time=t + 30 * DAY),
        Market("new", "polymarket", "Will Birch take the premier's office?", series="new",
               open_time=t - DAY, close_time=t + 30 * DAY),
    ]
    prices = [PricePoint("early", t - 20 * DAY, 0.5)] + [PricePoint(m.id, t, 0.5) for m in markets]
    data = MarketData(make_store(tmp_path / "synthetic.db", markets, prices))
    result = evaluate_cli(data, "fresh", None, 0, Pipeline(data), "none", tmp_path,
                          window=("2026-11-14", "2026-11-14"), both_arms=True, log=lambda _: None)
    assert {r["market_id"]: r["cohort"] for r in result["tasks"]} == {
        "early": "continuing_events", "later_rung": "continuing_events", "new": "new_events",
    }
    for key, headline in COHORTS.items():
        assert set(result["cohorts"][key]) == {"app", "app_fallback"}
        report = next(tmp_path.glob("fresh-*.md")).read_text(encoding="utf-8")
        assert headline in report


def test_fresh_guard_requires_pre_registration_and_logs_a_single_look(tmp_path, monkeypatch):
    from implied.app.evaluate import FRESH_LOOK, FRESH_PREREGISTRATION, TestSplitGuard, guard_test_split

    monkeypatch.setenv("IMPLIED_ALLOW_TEST", "1")
    log = tmp_path / "TEST_LOG.md"
    with pytest.raises(TestSplitGuard, match="pre-registration"):
        guard_test_split("fresh", log, "abc", "none", "fresh test")
    log.write_text(FRESH_PREREGISTRATION + "\n", encoding="utf-8")
    guard_test_split("fresh", log, "abc", "none", "fresh test")
    assert f"| {FRESH_LOOK} |" in log.read_text(encoding="utf-8")
    with pytest.raises(TestSplitGuard, match="already"):
        guard_test_split("fresh", log, "abc", "none", "fresh test")


def test_primary_range_is_the_raw_spread_and_the_dev_fitted_band_is_separate(tmp_path):
    """Display-only (review item 4): the model and the scored `range` band are unchanged."""
    from types import SimpleNamespace

    from implied.app.cli import BAND_LABEL, format_answer
    from implied.app.eval_report import example_line
    from implied.app.evaluate import _app_prediction

    contracts = [("win", "Will Xylophone win?", "x", 0.40)]
    (tmp_path / "padded").mkdir()
    (tmp_path / "raw").mkdir()
    padded_app = pipeline(tmp_path / "padded", contracts, reconstruction_padding=0.166)
    raw_app = pipeline(tmp_path / "raw", contracts, reconstruction_padding=0.0)
    padded, raw = padded_app.ask("Will Xylophone win?", AS_OF), raw_app.ask("Will Xylophone win?", AS_OF)

    assert padded.p == raw.p == pytest.approx(0.40)
    assert padded.spread == raw.spread == raw.range
    lo, hi = padded.spread
    assert lo < padded.p < hi and hi - lo < 0.1
    assert padded.range == pytest.approx((lo - 0.166, hi + 0.166))

    text = format_answer(padded)
    assert f"spread {lo * 100:.1f}-{hi * 100:.1f}% (input and model)" in text
    assert f"{BAND_LABEL} {(lo - 0.166) * 100:.1f}-{(hi + 0.166) * 100:.1f}%" in text
    assert text.index("spread") < text.index(BAND_LABEL)
    assert BAND_LABEL not in format_answer(raw)

    task = SimpleNamespace(title="Will Xylophone win?", as_of=AS_OF, hidden=[])
    record = _app_prediction(padded_app, task, fallback=False)
    assert record["range"] == pytest.approx([lo - 0.166, hi + 0.166])  # still the scored band
    assert record["spread"] == pytest.approx([lo, hi])
    row = {"title": "Will Xylophone win?", "as_of": AS_OF, "truth": 0.40, "event": "x",
           "systems": {"app": record, "app_fallback": record, "nearest": {"p": 0.40}}}
    assert f"spread {lo:.2%}–{hi:.2%}, 90% band (dev-fitted) {lo - 0.166:.2%}–{hi + 0.166:.2%}" in example_line(row)
    legacy = {**row, "systems": {**row["systems"], "app": {**record, "spread": None}}}
    assert f"range {lo - 0.166:.2%}–{hi + 0.166:.2%}" in example_line(legacy)
