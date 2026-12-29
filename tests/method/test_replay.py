"""The time machine: nothing from after the replay date may reach a prompt (docs/method/TIME_MACHINE.md).

Each leak test plants one fact from the future. With the time filter on, the prompt must be the same to the letter. With the filter off, the prompt must
change, and the check must stop the program. Otherwise the test would prove nothing.
"""
import json
from datetime import date

import pytest

from implied.method.replay import choose as C
from implied.method.replay import inputs as I
from implied.method.replay import news as N
from implied.method.replay import world as W
from implied.news.index import build as build_index
from implied.news.search import AsOfLeak
from implied.outcomes import rules as R
from implied.outcomes.election_dates import ElectionDates
from implied.outcomes.facts import Builder
from implied.outcomes.news import RecentIndex, open_index
from tests.news_fixtures import make_corpus
from tests.outcomes_fixtures import BANNED, QUIET, cpi, small_world

DAY, DEADLINE, OWN = date(2026, 5, 4), date(2026, 5, 12), "kalshi:KXSNACK-26MAY12-T0.3"
T = R.ts(DAY)
RELATED = "kalshi:KXSNACKTAX-26JUN20"


def rows(folder, k, news=lambda q, t: [], name="k.db", market=OWN, reserved=None):
    """The same question and date, with the time filter on and off."""
    w, links = W.build(k.write(folder / name), reserved or W.Reserved(BANNED), ElectionDates(), log=QUIET)
    b = Builder(w, I.OtherQuestions(w, links.index), {})
    return [I.row_for(w, b, news, w.at[market], DAY, DEADLINE, time_filter=f) for f in (True, False)]


def leaks(row):
    with pytest.raises(R.LeakError):
        I.check(row["facts"], DAY, row["event_id"])


def test_the_prompt_has_something_to_leak(tmp_path):
    on, _ = rows(tmp_path, small_world())
    assert "Of the last 6 results" in on["prompt"] and "42%: Will Freedonia repeal" in on["prompt"] and "8 days left" in on["prompt"]
    assert "61%" not in on["prompt"]                                  # its own price
    I.check(on["facts"], DAY, on["event_id"])


@pytest.mark.parametrize("settled", [T, R.ts("2026-05-20")])           # exactly at the replay date is already too late
def test_a_planted_future_result_never_reaches_the_prompt(tmp_path, settled):
    plain, planted = small_world(), small_world()
    cpi(plain, 2025, 10, None, settled=None)
    cpi(planted, 2025, 10, 9.9, settled=settled)
    (a, _), (b, off) = rows(tmp_path, plain, name="a.db"), rows(tmp_path, planted, name="b.db")
    assert a["prompt"] == b["prompt"] and "9.9" not in b["prompt"]
    assert 9.9 in [x["value"] for x in off["facts"]["plain_words"]["results"]]
    assert settled == T or "The latest earlier result was 9.9" in off["prompt"]
    leaks(off)


def test_a_planted_future_price_never_reaches_the_prompt(tmp_path):
    worlds = [small_world(), small_world()]
    for k in worlds:
        k.candles = [c for c in k.candles if not (c[0] == RELATED and c[1] >= T)]
    worlds[1].candles.append([RELATED, T, None, None, None, 0, 0, 0.93, 0.93, "mid", None])       # stamped exactly at the replay date
    (a, _), (b, off) = rows(tmp_path, worlds[0], name="a.db"), rows(tmp_path, worlds[1], name="b.db")
    assert a["prompt"] == b["prompt"] and "42%: Will Freedonia" in b["prompt"]
    assert "93%: Will Freedonia" in off["prompt"]
    leaks(off)


def corpus(folder):
    snack = {"domain": "b.com", "orgs": "snack price index"}
    make_corpus(folder, {"20260502120000": [{**snack, "url": "https://a.com/1", "title": "Central bank economists expect Ruritania snack price index rise after poor harvest"}],
                         "20260504000000": [{**snack, "url": "https://b.com/2", "title": "Shoppers stunned as Ruritania confirmed record rise of snack price index"}]})
    build_index(folder, log=lambda *_: None)
    return folder / "index.sqlite"


def test_a_planted_future_headline_never_reaches_the_prompt(tmp_path):
    news = I.searcher(open_index(corpus(tmp_path)))
    on, off = rows(tmp_path, small_world(), news)
    assert "economists expect" in on["prompt"] and "confirmed" not in on["prompt"]
    assert "confirmed" in off["prompt"]
    leaks(off)


def test_the_search_itself_stops_a_future_headline_when_its_filter_is_off(tmp_path, monkeypatch):
    index = open_index(corpus(tmp_path))
    question = "Will the Ruritania snack price index rise?"
    assert [x["title"] for x in N.headlines(index, question, T)] == ["Central bank economists expect Ruritania snack price index rise after poor harvest"]
    monkeypatch.setattr(RecentIndex, "_eligible", lambda self, pos, t_as, doc_mod: self.first_seen[pos] >= 0)
    with pytest.raises(AsOfLeak):
        N.headlines(open_index(tmp_path / "index.sqlite"), question, T)


def test_a_market_that_opens_later_is_not_counted_and_not_shown(tmp_path):
    after = small_world()
    after.event("KXSNACKBAN", "KXSNACKBAN-26JUN25", "Will Freedonia ban the snack?", "politics")
    after.market("KXSNACKBAN-26JUN25", "", "Will Freedonia ban snack imports if the snack price index rises by June 25, 2026?", "x", "2026-05-05", "2026-06-25", 0, 1, "", "Yes", price=0.2)
    assert rows(tmp_path, small_world(), name="a.db")[0]["prompt"] == rows(tmp_path, after, name="b.db")[0]["prompt"]


def test_the_own_outcome_and_early_closing_do_not_change_the_prompt(tmp_path):
    after = small_world()
    for m in [m for m in after.markets if "KXSNACK-26MAY12" in m]:
        after.markets[m][6] = T + 3600
        after.settlements[m] = [m, "no", 0, T + 7200, 0.0, "0.05"]
    assert rows(tmp_path, small_world(), name="a.db")[0]["prompt"] == rows(tmp_path, after, name="b.db")[0]["prompt"]


def test_no_price_of_the_question_its_series_or_a_twin(tmp_path):
    k = small_world()
    cpi(k, 2026, 6, None, opened="2026-04-01", closed="2026-06-12", settled=None, price=0.77)      # next month's question of the same series
    k.event("KXCOPY", "KXCOPY-26MAY13", "Snack price index", "economics")
    k.market("KXCOPY-26MAY13", "", "Will the Ruritania snack price index rise by more than 0.3% on May 12, 2026?", "If it rises by more than 0.3% on May 12, 2026, then Yes.",
             "2026-03-01", "2026-05-12", 1, 1, "", "Yes", price=0.66)
    on, _ = rows(tmp_path, k)
    assert "77%" not in on["prompt"] and "66%" not in on["prompt"] and "61%" not in on["prompt"]


def test_reserved_events_their_twins_and_sealed_events_are_never_loaded(tmp_path):
    k = small_world()
    k.markets[RELATED][19] = 1                                                                      # sealed: no result by 30 November
    w, _ = W.build(k.write(tmp_path / "k.db"), W.Reserved(BANNED, {"KXPARADE-26MAY31": "test"}), ElectionDates(), log=QUIET)
    state = {e.id: W.why_banned(e) for e in w.events}
    assert state["KXKEPT-26MAY31"] == "D-54" and state["KXTWIN-26JUN05"] == "twin of a reserved event" and state["KXPILOT-26MAY20"] == "pilot candidates"
    assert state["KXPARADE-26MAY31"] == "outcome-v1 test split" and state["KXSNACKTAX-26JUN20"] == "sealed"
    for e in w.events:
        if e.banned:
            assert all(w.outcome[i] == -1 and w.last_price(i, R.NEVER, R.NEVER) is None for i in e.markets)


def test_a_headline_can_be_left_out_and_the_rest_is_numbered_again(tmp_path):
    on, _ = rows(tmp_path, small_world(), lambda q, t: [{"title": f"H{n}", "site": "", "url": "", "known_at": T - n} for n in (1, 2, 3)])
    assert I.prompt(on) == on["prompt"] and "1. 2026-05-03: H1\n2. 2026-05-03: H2\n3. 2026-05-03: H3" in on["prompt"]
    assert I.prompt(on, (1,)).endswith("1. 2026-05-03: H2\n2. 2026-05-03: H3")


def test_near_copies_are_shown_once():
    a, b, c = (set(x.split()) for x in ("china raises rare earth export limits", "china raises rare earth export limits again", "japan talks about rare earth"))
    assert N._near_copy(a, b) and not N._near_copy(a, c)


def test_the_choice_does_not_depend_on_the_outcome(tmp_path):
    import sqlite3
    from collections import Counter
    out = []
    for flip in (False, True):
        k = small_world()
        k.event("KXFERRY", "KXFERRY-26JUN01", "Will the Corvania ferry treaty be signed?", "politics")
        m = k.market("KXFERRY-26JUN01", "", "Will the Corvania ferry treaty be signed by June 1, 2026?", "If signed by June 1, 2026, then Yes.", "2026-01-02", "2026-06-01", int(flip), 1,
                     "", "Yes", price=0.4)
        for c in k.candles:
            if c[0] == m:
                c[5] = 500
                c[7] = 0.4 if c[1] < R.ts("2026-03-02") else 0.7
        p = k.write(tmp_path / f"{flip}.db")
        w, _ = W.build(p, W.Reserved(BANNED), ElectionDates(), log=QUIET)
        out.append(C.candidates(w, 0.15, 20_000, 12, sqlite3.connect(p), Counter()))
    assert len(out[0]) == 1 and out[0] == out[1] and out[0][0]["event_id"] == "KXFERRY-26JUN01"
    assert out[0][0]["dates"][0] == "2026-01-12" and all(date.fromisoformat(d).weekday() == 0 for d in out[0][0]["dates"])


def test_a_question_that_shares_a_name_is_not_a_related_price(tmp_path):
    assert I.names("Will Dem Nominee be James Talarico AND GOP Nominee be Ken Paxton for Nov 2026?") >= {"talarico", "paxton"}
    assert not I.names("Will the Democratic Party win the House in November?")
    k = small_world()
    k.event("KXLEADER", "KXLEADER-26JUN25", "Ruritania snack tax", "politics")
    k.market("KXLEADER-26JUN25", "", "Will the snack price index minister of Ruritania resign by June 25, 2026?", "x", "2026-04-01", "2026-06-25", 0, 1, "", "Yes", price=0.28)
    assert "28%" not in rows(tmp_path, k)[0]["prompt"]


# -- the run and the score

def answer(i, p, seed=1, used=(), part="main", kind=None):
    return {"key": f"{part}|{kind or ''}|{i}|{seed}", "id": i, "part": part, "kind": kind, "seed": seed, "sha": "s", "model": "m", "p": p, "used": [list(u) for u in used], "reasoning": "r"}


def fake_rows():
    news = [{"title": f"H{n}", "url": f"u{n}", "site": "s", "known_at": 1} for n in (1, 2, 3)]
    rate = {"series": None, "topic": {"rate": 0.3}}
    return [{"id": f"E:{d}", "event_id": "E", "as_of": f"2026-02-0{d}", "deadline": "2026-05-01", "question": "Q", "rules_short": "R", "text_block": "B", "text_rate": "S",
             "facts": {"news": news[: d + 1], "related": [], "starting_rate": rate}} for d in (1, 2)]


def test_the_jump_test_and_the_score():
    from implied.method.replay import score as S
    rows_, main = fake_rows(), []
    for s, (a, b) in enumerate([(0.2, 0.7), (0.3, 0.6), (0.1, 0.8)], 1):
        main += [answer("E:1", a, s), answer("E:2", b, s, [(3, "up"), (9, "up")])]
    again = [answer("E:1", 0.25, 101, part="again")]
    jumps = S.pick_jumps(rows_, S.group(main + again, "main"), S.spread(S.group(main, "main"), S.group(again, "again"))["p90"])
    assert [(j["named"], j["move"], j["named_is_new"]) for j in jumps] == [(3, 0.5, True)] and jumps[0]["control"] in (1, 2)
    late = [answer("E:2", 0.3, 1, part="without", kind="named"), answer("E:2", 0.7, 1, part="without", kind="control")]
    r = S.results(rows_, main + again + late, {"E": [0.4, 0.9]}, {"E": {"outcome": 1, "settled": "2026-02-10"}}, jumps)
    q = r["questions"][0]
    assert q["ours"] == [0.2, 0.7] and q["low"] == [0.1, 0.6] and q["high"] == [0.3, 0.8]
    assert q["jumps"][0]["without_named_share_gone"] == 0.8 and q["jumps"][0]["without_control_share_gone"] == 0.0
    assert r["average"]["ours"]["distance"] == 0.55 and r["average"]["market"]["brier"] == 0.185 and q["closer"] == {"ours": 0, "market": 2, "dates": 2}
    assert q["news"][1][2]["up"] == 3 and r["run_to_run"]["mean"] == 0.05


def test_the_run_goes_on_where_it_stopped_and_never_opens_the_answers(tmp_path, monkeypatch):
    from implied.method.replay import run as X
    folder = tmp_path / "eval"
    folder.mkdir()
    (folder / "inputs.jsonl").write_text("".join(json.dumps({**r, "prompt": I.prompt(r)}) + "\n" for r in fake_rows()), encoding="utf-8")
    monkeypatch.setattr(X, "OUT", folder)                                       # there is no market_line.json and no outcomes.json here
    asked = []
    monkeypatch.setattr(X, "post", lambda *a: None)
    monkeypatch.setattr(X, "ask", lambda model, message, seed: asked.append((message, seed)) or {"p": 0.5, "used": [], "reasoning": ""})
    stop = iter([False, False, True])
    monkeypatch.setattr(X, "should_stop", lambda: next(stop, False))
    args = ["--part", "main", "--samples", "2", "--out", str(tmp_path / "o"), "--done", str(tmp_path / "done")]
    assert X.main(args) == X.STOPPED and len(asked) == 2 and not (tmp_path / "done").exists()
    assert X.main(args) == 0 and len(asked) == 4 and len(set(asked)) == 4 and (tmp_path / "done").exists()
