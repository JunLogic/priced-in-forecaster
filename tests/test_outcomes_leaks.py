"""The planted-future tests L1 to L6 of docs/model/DATASET_SPEC.md.

Each one adds a fact from after as_of and requires the same bytes. Each one then switches the time filter off and requires a change:
otherwise the planted fact would not matter to the row, and the test would prove nothing.
"""
import json

import pytest

from implied.news.index import build as build_index
from implied.news.search import AsOfLeak
from implied.outcomes import rules as R
from implied.outcomes.news import RecentIndex, headlines, open_index, with_headlines
from tests.news_fixtures import make_corpus
from tests.outcomes_fixtures import Built, as_bytes, cpi, small_world


def snack_row(b, last=True):
    rows = sorted((r for r in b.rows.values() if r["event_id"] == "KXSNACK-26MAY12"), key=lambda r: r["as_of"])
    assert rows
    return rows[-1 if last else 0]


def parade_row(b):
    return min((r for r in b.rows.values() if r["event_id"] == "KXPARADE-26MAY31"), key=lambda r: r["as_of"])


@pytest.fixture
def base(tmp_path):
    return Built(small_world(), tmp_path)


def both(tmp_path, before, after, row_id, without=()):
    """The row in two worlds, with the filter on and off."""
    on = [Built(k, tmp_path, name=f"on{n}.db").rows[row_id] for n, k in enumerate((before, after))]
    off = [Built(k, tmp_path, time_filter=False, name=f"off{n}.db").rows[row_id] for n, k in enumerate((before, after))]
    assert as_bytes(on[0], *without) == as_bytes(on[1], *without), "a fact from after as_of changed the row"
    assert as_bytes(off[0], *without) != as_bytes(off[1], *without), "the planted fact does not matter even without the filter"
    return on, off


def test_the_row_has_something_to_leak(base):
    r = snack_row(base)
    f = r["facts"]
    assert len(f["plain_words"]["results"]) == 6 and f["starting_rate"]["series"]["events"] == 6
    assert [x["market_id"] for x in f["related"]] == ["kalshi:KXSNACKTAX-26JUN20"]
    assert "Of the last 6 results" in r["prompt"] and "42%: Will Freedonia repeal" in r["prompt"]


def test_L1_an_earlier_result_settled_one_second_later(tmp_path, base):
    r = snack_row(base)
    before, after = small_world(), small_world()
    t = R.ts(r["as_of"])
    for k, settled in ((before, None), (after, t + 1)):
        cpi(k, 2025, 10, None if settled is None else 9.9, settled=settled)
    _, off = both(tmp_path, before, after, r["row_id"])
    assert 9.9 in [x["value"] for x in off[1]["facts"]["plain_words"]["results"]]
    # and one second before as_of it does count
    now = small_world()
    cpi(now, 2025, 10, 9.9, settled=t - 1)
    assert "9.9" in Built(now, tmp_path, name="now.db").rows[r["row_id"]]["prompt"]


def test_L2_a_related_price_one_second_later(tmp_path, base):
    r = snack_row(base)
    t = R.ts(r["as_of"])
    worlds = [small_world(), small_world()]
    for k in worlds:                                            # no later prices of the related market in the plain world
        k.candles = [c for c in k.candles if not (c[0].endswith("KXSNACKTAX-26JUN20") and c[1] > t)]
    worlds[1].candles.append(["kalshi:KXSNACKTAX-26JUN20", t + 1, None, None, None, 0, 0, 0.99, 0.99, "mid", None])
    on, off = both(tmp_path, *worlds, r["row_id"])
    assert "42%: Will Freedonia" in on[1]["prompt"] and "99%: Will Freedonia" in off[1]["prompt"]


def test_L3_a_headline_first_seen_at_as_of(tmp_path, base, monkeypatch):
    r = snack_row(base)
    day = r["as_of"].replace("-", "")
    early = f"{R.day_of(R.ts(r['as_of']) - R.DAY)}".replace("-", "") + "120000"
    make_corpus(tmp_path, {early: [{"url": "https://a.com/1/snack-price-index", "domain": "a.com", "title": "Ruritania snack price index expected to rise", "orgs": "snack price index"}],
                           day + "000000": [{"url": "https://b.com/2/snack-price-index", "domain": "b.com", "title": "Ruritania snack price index: rise of 0.35 percent confirmed", "orgs": "snack price index"}]})
    build_index(tmp_path, log=lambda *_: None)
    index = open_index(tmp_path / "index.sqlite")
    t = R.ts(r["as_of"])
    on = with_headlines(r, headlines(index, r["question"], t))
    assert "expected to rise" in on["prompt"] and "confirmed" not in on["prompt"]
    assert "confirmed" not in on["prompt_nonews"] and on["prompt_nonews"] == r["prompt"]
    late = headlines(index, r["question"], t + 1)                # one second later it is there
    assert "confirmed" in with_headlines(r, late, check=False)["prompt"]
    with pytest.raises(R.LeakError):                             # and the last check would have caught it
        with_headlines(r, late)
    monkeypatch.setattr(RecentIndex, "window", R.DAY // 4)       # headlines older than the window are not shown
    assert not headlines(open_index(tmp_path / "index.sqlite"), r["question"], t)


def test_L3_with_the_time_filter_off_the_planted_headline_is_still_stopped(tmp_path, base, monkeypatch):
    r = snack_row(base)
    day = r["as_of"].replace("-", "")
    make_corpus(tmp_path, {day + "000000": [{"url": "https://b.com/2/snack-price-index", "domain": "b.com", "title": "Ruritania snack price index: rise of 0.35 percent confirmed", "orgs": "snack price index"}]})
    build_index(tmp_path, log=lambda *_: None)
    t = R.ts(r["as_of"])
    assert not headlines(open_index(tmp_path / "index.sqlite"), r["question"], t)
    monkeypatch.setattr(RecentIndex, "_eligible", lambda self, pos, t_as, doc_mod: self.first_seen[pos] >= 0)
    with pytest.raises(AsOfLeak):                              # the search itself checks every hit again
        headlines(open_index(tmp_path / "index.sqlite"), r["question"], t)


def test_L4_the_market_closes_early_the_day_after(tmp_path, base):
    r = snack_row(base, last=False)
    t = R.ts(r["as_of"])
    after = small_world()
    for mid in [m for m in after.markets if "KXSNACK-26MAY12" in m]:
        after.markets[mid][6] = t + R.DAY
        after.settlements[mid] = [mid, "yes", 1, t + R.DAY + 60, 1.0, "0.75"]
    # weight and primary depend on how many later dates are left. They are not shown to a model.
    both(tmp_path, small_world(), after, r["row_id"], without=("weight", "primary"))


def test_L5_the_own_outcome_is_flipped(tmp_path, base):
    r = snack_row(base)
    after = small_world()
    mid = r["market_id"]
    s = after.settlements[mid]
    after.settlements[mid] = [mid, "no" if s[2] else "yes", 1 - s[2], s[3], 1.0 - s[4], s[5]]
    both(tmp_path, small_world(), after, r["row_id"])
    a, b = base.rows, Built(after, tmp_path, name="again.db").rows
    assert set(a) == set(b)
    before = [x for x in a if R.ts(a[x]["as_of"]) <= s[3]]
    assert len(before) > 5
    for row_id in before:                                        # no row of the whole dataset dated before the settlement changes
        assert as_bytes(a[row_id]) == as_bytes(b[row_id])


def test_L6_a_new_outcome_opens_after_as_of(tmp_path, base):
    r = parade_row(base)
    after = small_world()
    opened = R.day_of(R.ts(r["as_of"]) + R.DAY).isoformat()
    after.market("KXPARADE-26MAY31", "DUN", "Will Dunmere host the lantern parade by May 31, 2026?", "If Dunmere hosts the lantern parade by May 31, 2026, then the "
                 "market resolves to Yes.", opened, "2026-05-31", 0, 1, "Dunmere", "Dunmere", "custom")
    on, off = both(tmp_path, small_world(), after, r["row_id"])
    assert "one of 3 listed" in on[1]["prompt"] and "one of 4 listed" in off[1]["prompt"]


def test_the_last_check_stops_a_late_fact(base):
    from implied.outcomes.facts import check_known
    r = json.loads(json.dumps(snack_row(base)))
    check_known(r, R.ts(r["as_of"]))
    r["facts"]["starting_rate"]["topic"]["known_at"] = R.ts(r["as_of"])
    with pytest.raises(R.LeakError):
        check_known(r, R.ts(r["as_of"]))
