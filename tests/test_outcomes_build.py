"""Rules, exclusions, the locked test answers and repeatability of the outcome dataset."""
import json
import shutil
from datetime import date
from types import SimpleNamespace

import pytest

from implied.data.kalshi_deadlines import stated_deadline
from implied.outcomes import build, load, rules as R
from implied.outcomes.election_dates import ElectionDates
from implied.outcomes.facts import assemble, condition, meets, number
from implied.outcomes.source import exact_day, release_day
from tests.outcomes_fixtures import BANNED, QUIET, Built, as_bytes, cpi, small_world

NAN = float("nan")


# -- rules ------------------------------------------------------------------------------------------------------------------------------

def test_splits_follow_the_plan():
    assert [(s.name, str(s.first), str(s.last), R.day_of(s.settled_before - 1).isoformat()) for s in R.SPLITS] == [
        ("train", "2025-09-01", "2026-06-30", "2026-07-07"), ("tune", "2026-07-08", "2026-08-31", "2026-09-07"), ("test", "2026-09-08", "2026-11-30", "2026-11-30")]
    assert R.split_of(date(2026, 7, 3)) is None and R.split_of(date(2026, 12, 1)) is None and R.split_of(date(2026, 8, 31)).name == "tune"


def test_planned_dates_use_the_opening_and_the_deadline_only():
    opened = R.ts("2026-03-01") + 5
    d = R.planned_dates("KXA", date(2026, 5, 12), opened)
    assert set(d) == {0, 1, 2} and d == R.planned_dates("KXA", date(2026, 5, 12), opened)
    for b, day in d.items():
        assert R.BUCKETS[b][0] <= (date(2026, 5, 12) - day).days <= R.BUCKETS[b][1] and R.ts(day) >= opened + R.DAY
    assert R.planned_dates("KXA", date(2026, 3, 3), opened) == {}                   # not a full day old a day before the deadline
    assert min(R.planned_dates("KXA", date(2026, 5, 12), opened, date(2026, 5, 9)).values()) >= date(2026, 5, 9)


def test_middle_half_is_rounded_up():
    assert [list(R.middle_half(n)) for n in (1, 2, 3, 4, 5, 8)] == [[0], [0], [0, 1], [1, 2], [1, 2, 3], [2, 3, 4, 5]]


def test_above_is_not_at_least():
    assert meets("greater", 0.3, NAN, 0.3) is False and meets("greater_or_equal", 0.3, NAN, 0.3) is True
    assert meets("less", NAN, 5, 5) is False and meets("less_or_equal", NAN, 5, 5) is True and meets("between", 1, 2, 2) is True
    assert condition("greater", 0.3, NAN) == "above 0.3" and condition("custom", 0.3, NAN) is None
    assert [number(x) for x in ("-2.2100", "$1,234.5", "4.25%", "June 3", "", None, "3 to 4", "-$5")] == [-2.21, 1234.5, 4.25, None, None, None, None, -5.0]


def test_company_numbers_are_companies_whatever_kalshi_calls_them():
    assert R.topic_of("Financials", ["Companies", "KPIs"]) == R.topic_of("Companies", ["KPIs"]) == "companies"
    assert R.topic_of("Financials", ["Net Worth", "CEOs"]) == "markets" and R.topic_of("Financials", ["S&P 500"]) == "markets"


def test_a_published_number_is_open_until_it_is_published():
    q3 = "US real GDP growth in Q3 2026?"
    assert release_day("economics", date(2026, 9, 30), q3, "", "KXGDP-26OCT30", R.ts("2026-08-01")) == date(2026, 10, 30)
    assert release_day("politics", date(2026, 9, 30), q3, "", "KXGDP-26OCT30", R.ts("2026-08-01")) == date(2026, 9, 30)
    assert release_day("economics", date(2026, 9, 30), "Will it happen by Sep 30, 2026?", "", "KXA-26OCT30", R.ts("2026-08-01")) == date(2026, 9, 30)


def test_a_day_in_the_rules_beats_the_end_of_the_month():
    title, ev, op = "Will Trump announce it during his China trip?", "KXCHINAANNOUNCE-26MAY", R.ts("2026-05-10")
    rule = "If it is announced before May 17, 2026, then the market resolves to Yes."
    end = date(2026, 5, 31)
    assert stated_deadline(title, rule, ev, op)[0] in (end, date(2026, 5, 16))
    assert exact_day(stated_deadline(title, rule, ev, op)[0], title, rule, ev, op) == date(2026, 5, 16)
    assert exact_day(end, title, "If it is announced, then the market resolves to Yes.", ev, op) == end
    assert R.clean("A &amp; B") == "A & B"


def test_election_days():
    e, ev = ElectionDates(), lambda i, t: SimpleNamespace(id=i, title=t)
    day = lambda i, t, title="", stated=None, src=None: e.resolve(ev(i, t), title, stated, src)[0]
    end = date(2026, 12, 31)
    assert day("KXTXPRIMARY-01D26", "TX-01 Democratic nominee?") == date(2026, 3, 3)
    assert day("KXALPRIMARY-01R26", "AL-01 Republican nominee?") == date(2026, 8, 11)          # postponed for four districts
    assert day("KXALPRIMARY-04R26", "AL-04 Republican nominee?") == date(2026, 5, 19)
    assert day("KXHOUSERACE-WV02-26", "WV-02 House winner?") == date(2026, 11, 3)
    assert day("KXVOTEPRIMARY-X26", "Texas Senate Republican runoff: vote percent", stated=end, src="title") == date(2026, 5, 26)
    assert day("KXMIDTERMMOV-WVSENR", "West Virginia Senate margin of victory", "in the 2026 election") == date(2026, 11, 3)
    assert e.resolve(ev("KXDENMARKPM-26MAR24", "Who will be the Prime Minister of Denmark after their election?"), "", end, "rules") == (date(2026, 3, 24), date(2026, 2, 26))
    assert day("KXSNAPELECTIONFRANCE-27JAN01", "When will France announce a snap election?", stated=end, src="title") == end     # no election day at all
    assert day("KXA-26", "Will X win the special election for a seat in Ohio?") is None         # unknown day: no guess
    assert all(r["source_url"].startswith("https://") for r in e.rows) and len(e.rows) >= 90


# -- exclusions ---------------------------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def built(tmp_path_factory):
    return Built(small_world(), tmp_path_factory.mktemp("w"))


def test_excluded_events_and_their_twins_are_nowhere(built):
    w = built.world
    why = {e.id: e.banned for e in w.events}
    assert why["KXKEPT-26MAY31"] == "D-54" and why["KXPILOT-26MAY20"] == "pilot candidates" and why["KXTWIN-26JUN05"].startswith("twin")
    for e in w.events:
        if e.banned:
            assert all(w.settled[i] == R.NEVER and w.value[i] is None and w.price_at[i] == w.price_at[i + 1] for i in e.markets)   # never read
    text = json.dumps(list(built.rows.values()))
    assert not any(x in text for x in ("KXKEPT", "KXTWIN", "KXPILOT", "harbour ferry", "lighthouse"))


def test_a_banned_event_would_be_a_row_otherwise(tmp_path):
    k = small_world()
    from implied.outcomes import source
    free = source.Banned(BANNED.d54.__class__(frozenset(), frozenset(), frozenset()), frozenset(), frozenset())
    w, picks, *_ = build.prepare(k.write(tmp_path / "f.db"), None, free, log=QUIET)
    assert {"KXKEPT-26MAY31", "KXPILOT-26MAY20"} <= {w.events[e].id for e in picks}


# -- rows and files -----------------------------------------------------------------------------------------------------------------------

def test_no_answer_and_no_own_price_in_a_row(built):
    r = next(r for r in built.rows.values() if r["event_id"] == "KXSNACK-26MAY12")
    assert not {"outcome", "result", "label", "price", "own_price", "close_time", "settled_ts", "y"} & (set(r) | set(r["features"]))
    assert "61%" not in r["prompt"]                                                          # the own market's price in the fixture
    assert r["market_id"] not in json.dumps(r["facts"])


def test_monthly_questions_of_one_series_are_not_one_cluster(built):
    snack = {r["event_id"]: r["cluster_id"] for r in built.rows.values() if r["series"] == "KXSNACK"}
    assert len(snack) == 7 and len(set(snack.values())) == 7


def test_one_official_row_per_event_and_equal_votes(built):
    for e in {r["event_id"] for r in built.rows.values()}:
        mine = [r for r in built.rows.values() if r["event_id"] == e]
        assert sum(r["primary"] for r in mine) == 1 and sum(r["weight"] for r in mine) == pytest.approx(1, abs=1e-4)


def test_long_rows_lose_headlines_first(built):
    r = json.loads(json.dumps(next(r for r in built.rows.values() if r["event_id"] == "KXSNACK-26MAY12" and r["facts"]["related"])))
    news = [{"title": f"Headline {i} " + "word " * 20, "site": f"{i}.com", "url": "", "known_at": 1} for i in range(5)]
    count, trims = lambda s: len(s.split()) * 10, {"headlines": 0, "related markets": 0}
    before = len(assemble(r, news, None)["prompt"].split())
    from implied.outcomes import facts
    limit = facts.MAX_TOKENS
    try:
        facts.MAX_TOKENS = (before - 30) * 10
        out = assemble(r, news, count, trims)
    finally:
        facts.MAX_TOKENS = limit
    assert trims["headlines"] > 0 and trims["related markets"] == 0 and "Freedonia" in out["prompt"] and len(out["facts"]["news"]) == 5


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    """Two full builds through the command line, with a question in every split."""
    d = tmp_path_factory.mktemp("d")
    k = small_world()
    for m in (6, 7, 8, 9, 10, 11):
        cpi(k, 2026, m, 0.33, price=0.5)
    k.write(d / "k.db")
    old = build.Banned.load
    build.Banned.load = classmethod(lambda cls: BANNED)
    try:
        for name in ("one", "two"):
            assert build.main(["--kalshi-db", str(d / "k.db"), "--pm-db", "", "--out", str(d / name), "--no-tokens", "--skip-db-hash"]) == 0
    finally:
        build.Banned.load = old
    return d


def test_building_twice_gives_the_same_files(dataset):
    a, b = (json.loads((dataset / n / "manifest.json").read_text())["files_sha256"] for n in ("one", "two"))
    assert a == b and len(a) == 9 and not load.verify_hashes(dataset / "one")


def test_the_test_answers_are_locked(dataset):
    d = dataset / "one"
    assert load.load_rows("test", news=False, data=d) and load.load_labels("tune", data=d)
    for f in (load.load_labels, load.load_yardstick):
        with pytest.raises(load.LockedTestError):
            f("test", data=d)
        with pytest.raises(load.LockedTestError):
            f("test", final_look=1, data=d)                                                   # only the literal True opens it
    with pytest.raises(load.LockedTestError):
        load.read_jsonl(d / "TEST_LOCKED" / "labels_test.jsonl")
    with pytest.raises(load.LockedTestError):
        load.read_jsonl(d / "x" / ".." / "test_LOCKED" / "labels_test.jsonl")
    got = load.load_labels("test", final_look=True, data=d)
    assert set(got) == {r["row_id"] for r in load.load_rows("test", news=False, data=d)}


def test_nothing_about_the_test_answers_is_reported(dataset, capsys):
    text = (dataset / "one" / "manifest.json").read_text()
    m = json.loads(text)
    assert set(m["yes_rate_rows"]) == set(m["yes_rate_primary"]) == {"train", "tune"} and m["with"]["test"]["own market price"] is None


def test_every_label_belongs_to_its_split(dataset):
    d = dataset / "one"
    for s in ("train", "tune"):
        rows = {r["row_id"]: r for r in load.load_rows(s, news=False, data=d)}
        for x, y in load.load_labels(s, data=d).items():
            assert R.ts(rows[x]["as_of"]) < y["settled_ts"] < R.SPLIT[s].settled_before


def test_deadlines_that_are_only_in_the_rules_are_read_for_each_market(tmp_path):
    """Found in the trial build: the deadline of the first market was used for the whole event."""
    k = small_world()
    from implied.outcomes import source
    from implied.outcomes.election_dates import ElectionDates
    k.event("KXLEN", "KXLEN-26JAN01", "How long will the closure last?")
    for n, end in ((15, "October 16, 2025"), (24, "October 25, 2025")):
        k.market("KXLEN-26JAN01", f"{n}D", f"Will the closure last more than {n} days?",
                 f"If the closure lasts for above {n} days (through 10:00 AM ET {end}), then the market resolves to Yes.", "2025-10-02", "2025-11-20", 0, 1)
    w = source.load_wording(k.write(tmp_path / "x.db"), None, BANNED, ElectionDates(), log=QUIET)
    got = {w.ids[i]: date.fromordinal(int(w.deadline[i])) for i in range(len(w.ids)) if "KXLEN" in w.ids[i]}
    assert len(got) == 2 and len(set(got.values())) == 2, got


def test_the_twin_rows_carry_the_markets_own_rules(built):
    from implied.outcomes.links import row_for
    w = built.world
    mine = [i for i in range(len(w.ids)) if w.events[w.ev[i]].series == "KXSNACK"]
    for i in mine:
        assert row_for(w, i)["rules_primary"] == w.words(i)["primary"]


def test_the_folder_with_headlines_is_complete_on_its_own(dataset, tmp_path):
    pytest.importorskip("transformers")  # the token counts
    from implied.news.index import build as build_index
    from implied.outcomes import news
    from tests.news_fixtures import make_corpus
    d = shutil.copytree(dataset / "one", tmp_path / "data")
    before = {p.relative_to(d): p.read_bytes() for p in d.rglob("*") if p.is_file()}
    make_corpus(tmp_path / "news", {"20260301000000": [{"url": "https://a.com/1", "title": "Nothing to do with it", "orgs": "senate"}]})
    build_index(tmp_path / "news", log=lambda *_: None)
    assert news.main(["--data", str(d), "--index", str(tmp_path / "news" / "index.sqlite")]) == 0
    assert all((d / p).read_bytes() == b for p, b in before.items())                           # nothing there is changed
    out = d / "with_headlines"
    files = json.loads((out / "manifest.json").read_text())["files_sha256"]
    assert sorted(files) == sorted(json.loads((d / "manifest.json").read_text())["files_sha256"]) and not load.verify_hashes(d)
    assert all((out / n).read_bytes() == (d / n).read_bytes() for n in files if "rows_" not in n)
