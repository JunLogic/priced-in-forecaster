"""The 30B test (docs/method/LOCAL30B_PLAN.md and LOCAL30B_PLAN_v2.md): no model, no network, made-up questions only."""
import gzip
import hashlib
import json
from collections import Counter
from datetime import date, datetime, timezone

import pytest

from implied.local30b import draw as W, formula as F, live as L, packets as P, run as Run, score as S, step as X
from implied.local30b.__main__ import invented
from implied.local30b.build import build
from implied.local30b.news import News
from implied.method.bank.kalshi_live import rows_from_page
from implied.news.index import build as build_index
from implied.outcomes import rules as R
from tests.news_fixtures import make_corpus
from tests.outcomes_fixtures import BANNED, QUIET, Kalshi

AS_OF = R.ts("2027-01-06") + 63000                                # 17:30 UTC
iso = lambda t: datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
# (series, event title, question, category, price)
ASKS = [("KXPARADEX", "Will Ashford host the lantern parade?", "Will Ashford host the lantern parade by February 20, 2027?", "Politics", 0.37),
        ("KXHARBOUR", "Will the harbour ferry return?", "Will the harbour ferry service return by March 5, 2027?", "Politics", 0.22),
        ("KXZEMBLA", "Will China open a consulate in Zembla?", "Will China open a consulate in Zembla by February 27, 2027?", "Politics", 0.18),
        ("KXSNACKPACT", "Will Taiwan sign the snack pact?", "Will Taiwan sign the regional snack pact by March 12, 2027?", "Politics", 0.41),
        ("KXTINTAX", "Will Freedonia raise the tin tax?", "Will Freedonia raise the tin tax by March 19, 2027?", "Economics", 0.29),
        ("KXSNACK", "Snack price index rise on February 12, 2027?", "Will the Ruritania snack price index rise by more than 0.3% on February 12, 2027?", "Economics", 0.55)]


def market(ticker, title, price, sub="Yes", end="2027-04-01", volume=5000, opened="2026-12-20", **kw):
    return {"ticker": ticker, "title": title, "market_type": "binary", "status": "active", "yes_sub_title": sub, "no_sub_title": sub, "open_time": iso(R.ts(opened)),
            "close_time": iso(R.ts(end)), "latest_expiration_time": iso(R.ts(end)), "expected_expiration_time": iso(R.ts(end)), "rules_primary": f"If this happens ({title.rstrip('?')}), then the market resolves to Yes.",
            "rules_secondary": "", "yes_bid_dollars": f"{price - 0.01:.4f}", "yes_ask_dollars": f"{price + 0.01:.4f}", "last_price_dollars": f"{price:.4f}", "volume_fp": str(volume),
            "volume_24h_fp": "10", "open_interest_fp": "900", "result": "", "can_close_early": True, **kw}


def page():
    out = []
    for s, et, q, cat, price in ASKS:
        kw = {"strike_type": "greater", "floor_strike": 0.3, "sub": "Above 0.3%"} if s == "KXSNACK" else {}
        out.append({"event_ticker": f"{s}-27", "series_ticker": s, "title": et, "sub_title": "", "category": cat, "mutually_exclusive": False, "markets": [market(f"{s}-27-A", q, price, **kw)]})
    # the same question as the first one, in another event: its price must never be shown
    out.append({"event_ticker": "KXPARADETWIN-27", "series_ticker": "KXPARADETWIN", "title": "Will Ashford host the lantern parade?", "sub_title": "", "category": "Politics", "mutually_exclusive": False,
                "markets": [market("KXPARADETWIN-27-A", "Will Ashford host the lantern parade by February 28, 2027?", 0.36, volume=0)]})
    # related, but another fact
    out.append({"event_ticker": "KXLANTERNTAX-27", "series_ticker": "KXLANTERNTAX", "title": "Will Ashford tax lantern sellers?", "sub_title": "", "category": "Politics", "mutually_exclusive": False,
                "markets": [market("KXLANTERNTAX-27-A", "Will Ashford council tax lantern sellers at the parade before May 1, 2027?", 0.64, end="2027-05-02", volume=0)]})
    return {"events": out, "cursor": ""}


SETTLED = {"events": [{"event_ticker": "KXSNACK-26DEC12", "series_ticker": "KXSNACK", "title": "Snack price index rise on December 12, 2026?", "category": "Economics", "mutually_exclusive": False,
                       "markets": [market("KXSNACK-26DEC12-T0.3", "Will the Ruritania snack price index rise by more than 0.3% on December 12, 2026?", 0.5, end="2026-12-12", opened="2026-11-01",
                                          strike_type="greater", floor_strike=0.3, sub="Above 0.3%", result="yes", settlement_ts=iso(R.ts("2026-12-12") + 50000), expiration_value="0.7")]}]}


class Results:
    def __init__(self, page):
        self.page, self.asked = page, []

    def get(self, path, params):
        self.asked.append(params["series_ticker"])
        return json.dumps(self.page if params["series_ticker"] == "KXSNACK" else {"events": []}).encode()


def headline(stamp, title, n):
    return stamp, [{"url": f"https://site{n}.com/{n}", "domain": f"site{n}.com", "title": title, "orgs": ""}]


EARLY = dict([headline("20261215120000", "Ashford council backs bid to host the lantern parade", 1), headline("20270104120000", "Ashford lantern parade organisers find a new host square", 2),
              headline("20261220120000", "Taiwan minister ready to sign the regional snack pact", 3), headline("20261222120000", "Freedonia cabinet wants to raise the tin tax in March", 4),
              headline("20270105000000", "Kalshi traders put the chance that Ashford will host the lantern parade at 37%", 5)])


def snapshot(folder, pages=None):
    d = folder / "snap" / "20270106T173000Z"
    (d / "raw").mkdir(parents=True)
    pack = lambda p, x: p.write_bytes(gzip.compress(json.dumps(x).encode()))
    pg = pages or page()
    scope = {e["series_ticker"]: (e["category"].lower(), []) for e in pg["events"]}
    rows, events, _ = rows_from_page(pg, scope, AS_OF)
    assert len(rows) == sum(len(e["markets"]) for e in pg["events"])
    pack(d / "rows.json.gz", rows), pack(d / "events.json.gz", events), pack(d / "raw" / "kalshi_events_00001.json.gz", pg)
    pack(d / "raw" / "kalshi_series.json.gz", {"series": [{"ticker": s, "frequency": "monthly" if s == "KXSNACK" else "custom", "tags": []} for s in scope]})
    (d / "snapshot.json").write_text(json.dumps({"snapshot_id": d.name, "as_of": AS_OF}))
    return d


def history(folder):
    k = Kalshi()
    for m, v in ((9, 0.1), (10, 0.5), (11, 0.2)):
        e = f"KXSNACK-26{'SEP OCT NOV'.split()[m - 9]}12"
        month = ("September", "October", "November")[m - 9]
        k.event("KXSNACK", e, f"Snack price index rise on {month} 12, 2026?", "economics", recurring=1)
        k.market(e, "T0.3", f"Will the Ruritania snack price index rise by more than 0.3% on {month} 12, 2026?", "If this happens, then the market resolves to Yes.",
                 f"2026-{m - 1:02d}-01", f"2026-{m:02d}-12", int(v > 0.3), 1, f"{v}", "Above 0.3%", "greater", 0.3)
    return k.write(folder / "k.db")


def news(folder, files=EARLY):
    make_corpus(folder / "news", files)
    ix = folder / "news" / "index.sqlite"
    build_index(folder / "news", ix, manifest_path=folder / "news" / "manifest.jsonl", log=QUIET)
    return [(ix, AS_OF - 70 * R.DAY, AS_OF)]


NOTHING = ({"events": ["KXOLD-1"], "series": ["KXOLD"], "tickers": ["KXOLD-1-A"], "sources": []}, None, set())


def words():
    """Word weights for the made-up questions; the frozen ones do not know lanterns."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    texts = [m["title"] for e in page()["events"] for m in e["markets"]]
    return TfidfVectorizer(stop_words="english", sublinear_tf=True, token_pattern=r"(?u)\b[A-Za-z][\w&'-]+\b").fit(texts)


def made(folder, name="out", n=6, files=EARLY, settled=SETTLED, gate=True, monkeypatch=None, **kw):
    if monkeypatch:
        monkeypatch.setattr("implied.local30b.build.GATE", 0.01)
    (folder / name).mkdir()
    base = folder / name
    return build(snapshot(base), base / "run", n=n, least=kw.pop("least", 1), history=history(base), pm=None, fetch=Results(settled), excluded=kw.pop("excluded", NOTHING), news_parts=news(base, files), banned=BANNED, words=words(), say=QUIET, **kw), base / "run"


@pytest.fixture
def ready(tmp_path, monkeypatch):
    return made(tmp_path, monkeypatch=monkeypatch)


load = lambda p: json.loads(p.read_text(encoding="utf-8"))
packet_of = lambda folder, t, arm="B": next(p for p in load(folder / "packets.json") if p["ticker"] == t and p["arm"] == arm)


# ---------------------------------------------------------------- the formula
def test_the_formula_is_the_frozen_one():
    w = F.weights()
    assert len(w["columns"]) == 31 and w["left_out"] == ["n_headlines"] and w["sha256"]["stored B2 forecasts"].startswith("4132a7d996e4f7f4")
    f = {c["name"]: c["mean"] for c in w["columns"] if "is" not in c}
    base = F.predict(f, "politics")
    assert 0.01 < base < 0.99 and F.predict({**f, "log_n_outcomes": 3.0}, "politics") < base
    with pytest.raises(KeyError):
        F.predict({k: v for k, v in f.items() if k != "distance_latest"}, "politics")


def test_the_formula_gives_what_scikit_learn_gives():
    np = pytest.importorskip("numpy")
    w = F.weights()
    rng = np.random.default_rng(0)
    for _ in range(20):
        f = {c["name"]: float(rng.normal(c["mean"], c["scale"])) for c in w["columns"] if "is" not in c}
        z = w["intercept"] + sum(c["weight"] * (((f[c["name"]] if "is" not in c else float(c["is"] == "economics")) - c["mean"]) / c["scale"]) for c in w["columns"])
        assert F.predict(f, "economics") == pytest.approx(min(max(1 / (1 + np.exp(-z)), 0.01), 0.99), abs=1e-12)


def test_the_word_weights_are_the_frozen_ones():
    import hashlib
    v = L.frozen_words()
    assert hashlib.sha256(json.dumps(sorted(v.vocabulary)).encode()).hexdigest() == "706261f835b5c10a81a2204f77142f0387f1d9b7d36c5215522fc3cae6197843"
    a, b, c = v.transform(["Will the Fed cut rates in March?", "Will the Fed raise rates in June?", "Will Oscar nominations include a sequel?"])
    assert (a @ b.T).sum() > 0.25 > (a @ c.T).sum()


# ---------------------------------------------------------------- build
def test_the_build_makes_questions_packets_and_hidden_prices(ready):
    m, out = ready
    qs = load(out / "questions.json")
    assert len(qs) == 6 and len({q["series"] for q in qs}) == 6 and m["drawn by topic"] == {"politics": 2, "geopolitics": 2, "economics": 2}
    assert load(out / "HIDDEN" / "prices.json")["KXPARADEX-27-A"] == 0.37
    assert all(P.intact(p) for p in load(out / "packets.json")) and len(load(out / "packets.json")) == 12
    text = (out / "questions.json").read_text(encoding="utf-8") + (out / "manifest.json").read_text(encoding="utf-8")
    assert '"price":' not in text                                 # no price of a question outside HIDDEN


def test_a_result_of_december_counts_and_one_after_the_snapshot_does_not(tmp_path, monkeypatch):
    q = lambda out: next(x for x in load(out / "questions.json") if x["series"] == "KXSNACK")["features"]
    _, out = made(tmp_path, "a", monkeypatch=monkeypatch)
    assert q(out)["n_results"] == 4 and q(out)["latest_yes"] == 1   # three in the history, one since
    late = json.loads(json.dumps(SETTLED))
    late["events"][0]["markets"][0]["settlement_ts"] = iso(AS_OF + 1)
    _, out = made(tmp_path, "b", settled=late, monkeypatch=monkeypatch)
    assert q(out)["n_results"] == 3 and q(out)["latest_yes"] == 0
    assert R.CUTOFF == R.ts("2026-12-01")                         # the dataset's own rule is back in force


def test_a_twin_is_never_shown_and_never_counted(ready):
    m, out = ready
    p = packet_of(out, "KXPARADEX-27-A")
    refs = [x["ref"] for x in p["items"] if x["kind"] == "market price"]
    assert refs == ["kalshi:KXLANTERNTAX-27-A"]
    q = next(x for x in load(out / "questions.json") if x["series"] == "KXPARADEX")
    assert q["features"]["n_related"] == 1


def test_a_headline_with_odds_is_thrown_out(ready):
    m, out = ready
    titles = [x["text"] for x in packet_of(out, "KXPARADEX-27-A")["items"] if x["kind"] == "headline"]
    assert len(titles) == 2 and not any("Kalshi" in t for t in titles)
    assert m["headlines thrown out because of odds or prices"] >= 1


def test_a_planted_later_headline_is_not_found_and_would_fail(tmp_path, monkeypatch, ready):
    late = {**EARLY, **dict([headline("20270106173000", "Ashford hosts the lantern parade: crowds arrive", 9)])}   # first seen at the very second of the snapshot
    _, out = made(tmp_path, "late", files=late, monkeypatch=monkeypatch)
    assert packet_of(out, "KXPARADEX-27-A") == packet_of(ready[1], "KXPARADEX-27-A")
    p = packet_of(out, "KXPARADEX-27-A")
    for known in (AS_OF, AS_OF + 3600, AS_OF + 86400):
        item = {"id": "H9", "kind": "headline", "text": "Ashford hosts the lantern parade", "source": "x.com", "date": R.day_of(known).isoformat(), "known_at": known, "ref": "u"}
        bad = P.packet({**p, "ticker": p["ticker"]}, "B", [*p["items"], item])
        assert any("H9" in x for x in P.problems(bad, set(), 0.37))
        good = [{"id": x["id"], "why": "It bears on the question.", "direction": "no effect", "strength": "none"} for x in bad["items"]]
        r = X.outcome(bad, json.dumps({"items": good}), 0.3)
        assert r["status"] == "fallback" and r["p"] == 0.3 and "later than the snapshot" in r["why"][0]
    # a false date on a late item does not help
    bad = P.packet(p, "B", [{**item, "date": "2027-01-02"}])
    assert P.problems(bad, set(), 0.37)


def test_a_packet_that_shows_the_hidden_price_fails(ready):
    _, out = ready
    p = packet_of(out, "KXPARADEX-27-A")
    assert P.shows_a_price("What Kalshi traders say about the lantern parade", p, 0.37)   # a betting site's name is enough
    assert not P.shows_a_price("Council at odds with parade organisers", p, 0.37)
    old = {"id": "H9", "kind": "headline", "source": "x.com", "date": "2027-01-02", "known_at": R.ts("2027-01-02"), "ref": "u"}
    for title in ("Polymarket: Ashford lantern parade at 37%", "Bookmakers make Ashford 2/1 to host the lantern parade", "Ashford lantern parade: 37% chance"):
        assert any("H9" in x for x in P.problems(P.packet(p, "B", [{**old, "text": title}]), set(), 0.37)), title
    own = {"id": "M9", "kind": "market price", "text": p["question"], "price": 0.37, "source": "Kalshi", "date": "2027-01-06", "known_at": AS_OF, "ref": "kalshi:KXPARADEX-27-A"}
    assert any("own market" in x for x in P.problems(P.packet(p, "B", [own]), {"kalshi:KXPARADEX-27-A"}, 0.37))
    assert any("does not belong" in x for x in P.problems({**p, "price": 0.37}, set(), 0.37))
    assert not P.problems(p, set(), 0.37)


def test_the_build_refuses_a_bad_packet(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "problems", lambda p, d, price: ["planted"] if p["arm"] == "C" else [])
    with pytest.raises(SystemExit, match="fail their checks"):
        made(tmp_path, monkeypatch=monkeypatch)
    assert not (tmp_path / "out" / "run" / "packets.json").exists()


def test_arm_c_gets_another_questions_evidence_of_the_same_topic(ready):
    _, out = ready
    qs = {q["ticker"]: q for q in load(out / "questions.json")}
    for t, q in qs.items():
        b, c = packet_of(out, t), packet_of(out, t, "C")
        assert (b["question"], b["rules"]) == (c["question"], c["rules"])
        if c["evidence_of"] != "none":
            d = qs[c["evidence_of"]]
            assert d["ticker"] != t and d["topic"] == q["topic"] and c["items"] == packet_of(out, d["ticker"])["items"]


def test_arm_c_never_shows_a_question_its_own_price():
    q = lambda t: {"ticker": t, "topic": "politics", "series": t}
    items = {"a": [{"ref": "x"}], "b": [{"ref": "a"}], "c": [{"ref": "y"}], "d": []}
    got = P.swap([q(t) for t in items], items, lambda q, x: x["ref"] == q["ticker"])
    assert got["a"] == "c" and got["b"] in "ac" and got["c"] in "ab" and got["d"] is None
    assert P.swap([q("a"), q("b")], items, lambda q, x: x["ref"] == q["ticker"])["a"] is None


def test_too_few_questions_stop_the_build(tmp_path, monkeypatch):
    with pytest.raises(W.TooFew, match="only 6 separate questions, 7 are needed. Stop and tell Arjun"):
        made(tmp_path, n=100, least=7, monkeypatch=monkeypatch)
    assert not (tmp_path / "out" / "run" / "questions.json").exists()


def rows_for_a_draw(n):
    word = lambda i: "".join(chr(97 + int(c)) for c in hashlib.sha256(str(i).encode()).hexdigest() if c.isdigit())[:20]
    return [{"ticker": f"KX{i}-1-A", "event_ticker": f"KX{i}-1", "series_ticker": f"KX{i}", "event_title": f"Will {word(i)} {word(-i - 1)}?", "title": f"Will {word(i)} {word(-i - 1)}?",
             "_topic": "economics" if i % 9 == 0 else "politics"} for i in range(n)]


@pytest.mark.parametrize("fit,asked", [(69, None), (70, 70), (79, 79), (100, 100), (104, 100)])
def test_69_stop_and_all_that_fit_from_70_to_100_are_asked(fit, asked, monkeypatch):
    monkeypatch.setattr(W, "one_event", lambda a, b, links: False)
    rows = rows_for_a_draw(fit)
    if asked is None:
        with pytest.raises(W.TooFew, match="only 69 separate questions, 70 are needed"):
            W.draw(rows, None)
        return
    got, facts = W.draw(rows, None)
    assert len(got) == asked == sum(facts["drawn by topic"].values()) and facts["separate questions"] == fit
    order = [r["ticker"] for r in got]
    assert order == [r["ticker"] for r in W.draw(rows[::-1], None)[0]] and order != sorted(order)
    assert [r["_topic"] for r in got[:20]].count("economics") < 6      # topics do not take turns: no balancing


@pytest.mark.parametrize("n,need", [(70, 28), (78, 32), (79, 32), (100, 40)])
def test_the_evidence_gate_is_a_share(n, need):
    from implied.local30b import GATE
    assert not need < GATE * n and need - 1 < GATE * n


def test_the_gate_grows_with_the_number_of_questions(tmp_path, monkeypatch):
    monkeypatch.setattr("implied.local30b.build.GATE", 1.0)            # every packet: the few without evidence are too many
    files = dict([headline("20261215120000", "Ashford council backs bid to host the lantern parade", 1)])
    with pytest.raises(SystemExit, match=r"FEASIBILITY GATE: only [1-5] of 6 packets hold evidence, 100% are needed"):
        made(tmp_path, files=files)


def test_the_gate_is_a_share_of_the_questions_drawn(tmp_path, monkeypatch):
    c, _ = made(tmp_path, "count", trial=True)
    full = c["packets with evidence"]
    assert 1 < full < 6
    monkeypatch.setattr("implied.local30b.build.GATE", full / 6)        # exactly enough
    assert made(tmp_path, "enough")[0]["packets with evidence"] == full
    monkeypatch.setattr("implied.local30b.build.GATE", (full + 0.4) / 6)   # a little more is needed: never rounded down
    with pytest.raises(SystemExit, match="FEASIBILITY GATE"):
        made(tmp_path, "short")


def test_the_gate_stops_a_run_without_evidence(tmp_path):
    with pytest.raises(SystemExit, match="FEASIBILITY GATE"):
        made(tmp_path, files=dict([headline("20261215120000", "Nothing about any of this", 1)]))
    assert not (tmp_path / "out" / "run" / "packets.json").exists()


def test_a_trial_writes_counts_only(tmp_path, monkeypatch):
    c, out = made(tmp_path, n=100, least=70, trial=True, monkeypatch=monkeypatch)   # a count never stops, however few there are
    assert c["separate questions"] == 6 and {p.name for p in out.iterdir()} == {"HIDDEN", "counts.json"}
    assert not any(s[0] in (out / "counts.json").read_text(encoding="utf-8") for s in ASKS)


def test_questions_of_the_live_experiment_and_earlier_banks_are_left_out(tmp_path, monkeypatch):
    out_ = ({"events": ["KXHARBOUR-27"], "series": ["KXTINTAX"], "tickers": ["KXZEMBLA-27-A"], "sources": []}, None, set())
    c, _ = made(tmp_path, n=3, trial=True, excluded=out_, monkeypatch=monkeypatch)
    assert c["separate questions"] == 3 and c["markets left after each rule"]["never used before"] == 3


def test_every_earlier_bank_is_found_or_the_draw_refuses(tmp_path):
    d = tmp_path / "priced-in-x" / "runs" / "harness" / "bench" / "compare-repeat-20261226"
    d.mkdir(parents=True)
    (d / "tasks.json").write_text(json.dumps({"tasks": [{"ticker": "KXA-1-B", "event_ticker": "KXA-1", "series_ticker": "KXA"}]}))
    (tmp_path / "DEMO" / "f" / "deep").mkdir(parents=True)
    (tmp_path / "DEMO" / "f" / "deep" / "record.json").write_text(json.dumps({"question": {"market_ticker": "KXB-2-C"}}))
    got = W.used_before(tmp_path, must=("compare-repeat",))
    assert got["series"] == {"KXA", "KXB"} and got["events"] == {"KXA-1", "KXB-2"}
    with pytest.raises(SystemExit, match="not found"):
        W.used_before(tmp_path, must=("skill-bench-1",))


def test_a_demo_without_a_market_name_is_known_or_stops_the_draw(tmp_path):
    rba = next(q for q in W.NAMELESS if "Reserve Bank of Australia" in q)
    d = tmp_path / "DEMO" / "forecasts" / "x"
    d.mkdir(parents=True)
    put = lambda text: (d / "record.json").write_text(json.dumps({"question": {"text": text}}))
    put(rba)
    assert "KXCBDECISIONAUSTRALIA" in W.used_before(tmp_path, must=())["series"]
    put("Will the harbour ferry service return?")
    with pytest.raises(SystemExit, match="name no market.*harbour ferry"):
        W.used_before(tmp_path, must=())
    (tmp_path / W.MORE).write_text(json.dumps({"Will the harbour ferry service return?": ["KXHARBOUR"]}))
    assert W.used_before(tmp_path, must=())["series"] == {"KXHARBOUR"}


def test_the_live_folder_is_not_read(tmp_path):
    d = tmp_path / W.LIVE_FOLDER / "eval" / "method_v1" / "x"
    d.mkdir(parents=True)
    (d / "tasks.json").write_text("not to be opened")
    assert W.used_before(tmp_path, must=())["sources"] == []


def test_the_live_pulls_must_be_found(monkeypatch):
    from implied.method.harness import track
    monkeypatch.setattr(track, "_git_ls", lambda *a: [])
    with pytest.raises(SystemExit, match="main folder"):
        W.live_events()


def test_the_model_sees_both_parts_of_the_rules_and_the_events_title(tmp_path, monkeypatch):
    pg = page()
    m = pg["events"][1]["markets"][0]
    m["rules_secondary"], m["title"] = "A trial run does not count.", "By March 5, 2027"
    monkeypatch.setattr("implied.local30b.build.GATE", 0.01)
    base = tmp_path / "b"
    base.mkdir()
    build(snapshot(base, pg), base / "run", n=6, least=1, history=history(base), pm=None, fetch=Results(SETTLED), excluded=NOTHING, news_parts=news(base), banned=BANNED, words=words(), say=QUIET)
    for p in load(base / "run" / "packets.json"):
        if p["ticker"].startswith("KXHARBOUR"):
            assert "A trial run does not count." in X.prompt(p) and "resolves to Yes." in X.prompt(p) and "Will the harbour ferry return?: By March 5" in p["question"]
            assert "QUESTION OPENED: 2026-12-20" in X.prompt(p)
            return
    pytest.fail("the ferry was not drawn")


def test_a_hole_in_the_headlines_is_refused(tmp_path):
    ix = news(tmp_path)[0][0]
    with pytest.raises(SystemExit, match="hole"):
        News([(ix, AS_OF - 70 * R.DAY, AS_OF - 30 * R.DAY), (ix, AS_OF - 28 * R.DAY, AS_OF)], AS_OF)
    with pytest.raises(SystemExit, match="too old"):
        News([(ix, AS_OF - 70 * R.DAY, AS_OF - R.DAY)], AS_OF)


def test_history_and_today_read_as_one_and_neither_is_changed(tmp_path):
    import sqlite3
    from implied.outcomes.source import ro
    for name, title, y in (("a.db", "old", 0), ("b.db", "new", 1)):
        c = sqlite3.connect(tmp_path / name)
        c.executescript(L.SCHEMA)
        c.execute("INSERT INTO markets VALUES ('kalshi:X', ?, '', '{}', 1, 2, 'E')", (title,))
        c.execute("INSERT INTO markets VALUES (?, 'own', '', '{}', 1, 2, 'E')", (f"kalshi:{name}",))
        c.execute("INSERT INTO kalshi_settlements VALUES ('kalshi:X', ?, 5, '')", (y,))
        c.execute("INSERT INTO kalshi_candles VALUES ('kalshi:X', ?, 0.5)", (10 + y,))
        c.commit(), c.close()
    before = [(tmp_path / n).read_bytes() for n in ("a.db", "b.db")]
    c = ro(f"{tmp_path / 'a.db'}|{tmp_path / 'b.db'}")
    assert sorted(c.execute("SELECT id, title FROM markets")) == [("kalshi:X", "new"), ("kalshi:a.db", "own"), ("kalshi:b.db", "own")]
    assert c.execute("SELECT outcome FROM kalshi_settlements").fetchall() == [(1,)] and c.execute("SELECT ts FROM kalshi_candles").fetchall() == [(11,)]
    for sql in ("DELETE FROM main.markets", "DELETE FROM today.markets"):
        with pytest.raises(sqlite3.OperationalError):
            c.execute(sql)
    c.close()
    assert before == [(tmp_path / n).read_bytes() for n in ("a.db", "b.db")]
    assert ro(tmp_path / "a.db").execute("SELECT title FROM markets WHERE id = 'kalshi:X'").fetchone() == ("old",)


# ---------------------------------------------------------------- the model step
PACK = P.packet({"ticker": "T", "as_of": AS_OF, "question": "Will Ashford host the parade?", "rules": "If it does, Yes.", "opened": "2026-12-20", "deadline": "2027-02-20"}, "B",
                [{"id": i, "kind": "headline", "text": f"Item {i}", "source": "a.com", "date": "2027-01-02", "known_at": R.ts("2027-01-02"), "ref": "u"} for i in ("H1", "H2", "H3")])
say = lambda *js: json.dumps({"items": [{"id": i, "why": "It bears on the question.", "direction": d, "strength": s} for i, d, s in js]})
GOOD = say(("H1", "Yes", "strong"), ("H2", "No", "slight"), ("H3", "no effect", "none"))


def test_the_sum_is_code_and_is_reproduced():
    r = X.outcome(PACK, GOOD, 0.3)
    assert r["status"] == "passed" and r["push"] == {"raw": 0.8, "used": 0.8}
    assert r["p"] == pytest.approx(F.sigmoid(F.logit(0.3) + 0.8))
    items = X.read(GOOD)
    assert X.check(PACK, items, 0.3, r["p"]) == [] and X.check(PACK, items, 0.3, r["p"] + 0.001) == ["the sum is not reproduced"]
    both = X.outcome(PACK, say(("H1", "No", "strong"), ("H2", "No", "strong"), ("H3", "No", "some")), 0.3)
    assert both["push"] == {"raw": -2.5, "used": -1.0}            # the limit
    assert X.outcome(PACK, say(("H1", "Yes", "strong"), ("H2", "Yes", "strong"), ("H3", "Yes", "some")), 0.99)["p"] == 0.99


@pytest.mark.parametrize("reply,why", [
    ("", "fixed form"), ("I think it is 40%.", "fixed form"), ('{"items": [{"id": "H1"', "fixed form"), ('{"items": [], "probability": 0.4}', "fixed form"),
    (say(("H1", "Yes", "some"), ("H2", "No", "slight")), "left an item out"),
    (say(("H1", "Yes", "some"), ("H2", "No", "slight"), ("H3", "Yes", "some"), ("H4", "Yes", "some")), "does not exist"),
    (say(("H1", "Yes", "some"), ("H1", "No", "slight"), ("H2", "Yes", "some"), ("H3", "Yes", "some")), "twice"),
    (say(("H1", "Yes", "huge"), ("H2", "No", "slight"), ("H3", "Yes", "some")), "not allowed"),
    (say(("H1", "Yes", "none"), ("H2", "No", "slight"), ("H3", "Yes", "some")), "not allowed"),
    (GOOD.replace("It bears on the question.", ""), "reason is missing")])
def test_a_broken_answer_gives_the_formulas_number(reply, why):
    r = X.outcome(PACK, reply, 0.27)
    assert r["status"] == "fallback" and r["p"] == 0.27 and any(why in w for w in r["why"]) and r["told"] == X.FALLBACK


def test_the_prompt_hides_the_formula_the_arm_and_every_example_value(ready):
    import re
    assert not re.search(r"\d", X.INSTRUCTIONS)
    _, out = ready
    q = next(x for x in load(out / "questions.json") if x["series"] == "KXPARADEX")
    text = X.prompt(packet_of(out, q["ticker"]))
    assert "arm" not in text.lower().replace("warm", "").split() and f"{q['formula']:.0%}" not in text and "37%" not in text and "KXPARADEX" not in text and "64%" in text


# ---------------------------------------------------------------- the run
class Replies:
    """A stand-in that answers from a list per call, or raises."""
    def __init__(self, *xs):
        self.xs, self.n = list(xs), 0

    def __call__(self, text, form, attempt):
        x = self.xs[min(self.n, len(self.xs) - 1)]
        self.n += 1
        if isinstance(x, Exception):
            raise x
        return x


def test_one_second_try_and_only_for_faults_and_unreadable_answers():
    for first in ("nonsense", TimeoutError("20 minutes")):
        a = Replies(first, GOOD)
        r = Run.one(PACK, 0.3, Run.StandIn(a))
        assert r["status"] == "passed" and a.n == 2 and r["tries"][0]["fault"]
    a = Replies("nonsense")
    r = Run.one(PACK, 0.3, Run.StandIn(a))
    assert a.n == 2 and r["status"] == "fallback" and r["p"] == 0.3 and "unreadable" in r["why"][0]
    a = Replies(ConnectionError("down"))
    assert Run.one(PACK, 0.3, Run.StandIn(a))["why"][0].startswith("no answer") and a.n == 2
    a = Replies(say(("H1", "Yes", "some")), GOOD)                 # readable, but it fails a check: no second try
    assert Run.one(PACK, 0.3, Run.StandIn(a))["status"] == "fallback" and a.n == 1
    a = Replies(GOOD)
    r = Run.one(P.packet(PACK, "B", []), 0.3, Run.StandIn(a))
    assert a.n == 0 and r["status"] == "empty" and r["p"] == 0.3 and r["told"] == X.EMPTY


def test_no_model_call_without_arjuns_go(ready, tmp_path, monkeypatch):
    _, out = ready
    monkeypatch.setattr(Run.Ollama, "_http", lambda *a, **k: pytest.fail("the model was called"))
    go = tmp_path / "go.json"
    for write in (None, {}, {"go": True}, {"go": "yes", "said": "go", "commit": "abc"}):
        if write is not None:
            go.write_text(json.dumps(write))
        for f in (Run.run, Run.technical):
            with pytest.raises(SystemExit, match="NO MODEL CALL"):
                f(out, go=go)
    full = "ab" * 20
    for commit in ("HEAD", "abc", full.upper()):                  # a name that moves, or a short one, freezes nothing
        go.write_text(json.dumps({"go": True, "said": "go", "commit": commit}))
        with pytest.raises(SystemExit, match="all 40 characters"):
            Run.check_go(go, lambda *a: "")
    go.write_text("{broken")
    with pytest.raises(SystemExit, match="cannot be read"):
        Run.check_go(go)
    go.write_text(json.dumps({"go": True, "said": "go", "commit": full}))
    git = lambda *a: {"rev-parse": "abc", "diff": "src/implied/local30b/step.py", "status": ""}[a[0]]
    with pytest.raises(SystemExit, match="not the reviewed commit"):
        Run.check_go(go, git)
    same = lambda *a: "abc" if a[0] == "rev-parse" else ""
    assert Run.check_go(go, same)["said"] == "go"
    # the questions must have been drawn by that code too
    assert Run.check_go(go, same, {"commit": full, "code as committed": True})
    drawn_by_other = lambda *a: "x.py" if a[0] == "diff" and a[2] == "other" else same(*a)
    for m, g in (({}, same), ({"commit": full, "code as committed": False}, same), ({"commit": "other", "code as committed": True}, drawn_by_other)):
        with pytest.raises(SystemExit, match="not drawn by the reviewed code"):
            Run.check_go(go, g, m)


def test_the_freeze_covers_the_lists_that_leave_questions_out():
    for f in ("eval/signal_confirm/excluded_from_training.json", "eval/kalshi_train/tasks_tune.json", "docs/model/election_dates.csv"):
        assert f in Run.CODE and (Run.ROOT / f).is_file()


def test_the_manifest_says_which_code_drew_the_questions(ready):
    m, _ = ready
    assert len(m["commit"]) in (0, 40) and isinstance(m["code as committed"], bool)


def test_a_dead_server_stores_nothing_and_the_run_goes_on_later(ready):
    _, out = ready
    down = Run.StandIn(Replies(ConnectionRefusedError("refused")))
    down.alive = lambda: False
    assert Run.run(out, down, stop=lambda: False, say=QUIET) == "stopped"
    stored = [load(f) for f in (out / "answers").glob("[BC]/*.json")]
    assert all(r["status"] == "empty" for r in stored) and not (out / "answers" / "DONE.json").exists()
    assert Run.run(out, Run.StandIn(invented), stop=lambda: False, say=QUIET) == "done"
    assert any(load(f)["status"] == "passed" for f in (out / "answers" / "B").glob("*.json"))


def test_a_server_that_cannot_run_the_model_does_not_use_up_the_run(ready):
    from urllib.error import HTTPError
    _, out = ready
    broken = HTTPError("http://x", 500, "out of memory", {}, None)
    assert Run.run(out, Run.StandIn(Replies(broken)), stop=lambda: False, say=QUIET) == "stopped"
    assert all(load(f)["status"] == "empty" for f in (out / "answers").glob("[BC]/*.json"))
    assert Run.technical(out, Run.StandIn(Replies(broken)))["readable answers"] == 0


@pytest.mark.parametrize("spare", ["fine", "unreadable"])
def test_a_fault_on_one_question_only_is_stored_and_does_not_loop(ready, spare):
    _, out = ready
    calls = []

    def answer(text, form, attempt):
        calls.append(text)
        if "tin tax by" in text:
            raise ConnectionResetError("this one kills it")
        if spare == "unreadable" and "host the lantern parade by" in text.split("ITEMS:")[0]:
            return "hm"
        return invented(text, form, 7)
    (out / "technical.json").write_text(json.dumps([packet_of(out, "KXPARADEX-27-A")]))   # the made-up snapshot has no question to spare
    m = load(out / "manifest.json")
    m["files_sha256"]["technical.json"] = hashlib.sha256((out / "technical.json").read_bytes()).hexdigest()
    (out / "manifest.json").write_text(json.dumps(m))
    assert Run.run(out, Run.StandIn(answer), stop=lambda: False, say=QUIET) == "done"
    r = next(load(f) for f in (out / "answers" / "B").glob("KXTINTAX*.json"))
    assert r["status"] == "fallback" and r["why"][0].startswith("no answer")


def test_a_slow_model_is_the_models_own_failure(ready):
    _, out = ready
    assert Run.run(out, Run.StandIn(Replies(TimeoutError("20 minutes"))), stop=lambda: False, say=QUIET) == "done"
    assert any(load(f)["status"] == "fallback" for f in (out / "answers" / "B").glob("*.json"))


def test_the_server_is_asked_three_times_before_it_counts_as_down(monkeypatch):
    monkeypatch.setattr(Run.time, "sleep", lambda s: None)
    n = Counter()

    def http(self, path, body=None, timeout=30):
        n[path] += 1
        if n[path] < 3:
            raise ConnectionRefusedError
        return {"version": "1"}
    monkeypatch.setattr(Run.Ollama, "_http", http)
    assert Run.Ollama(host="http://x").alive() and n["/api/version"] == 3
    monkeypatch.setattr(Run.Ollama, "_http", lambda *a, **k: (_ for _ in ()).throw(ConnectionRefusedError()))
    assert not Run.Ollama(host="http://x").alive()


def test_the_real_run_wants_the_three_technical_questions_first(ready, monkeypatch):
    _, out = ready
    monkeypatch.setattr(Run, "check_go", lambda *a, **k: {})
    monkeypatch.setattr(Run.Ollama, "about", lambda self: {"model": "m", "digest": "d1", "server": "1"})
    monkeypatch.setattr(Run.Ollama, "ask", lambda *a: pytest.fail("the model was called"))
    for found in (None, {"readable answers": 3, "digest": "another"}, {"readable answers": 0, "questions": 3, "digest": "d1"}):
        if found:
            (out / "technical_result.json").write_text(json.dumps(found))
        with pytest.raises(SystemExit, match="technical questions come first"):
            Run.run(out, say=QUIET)


def test_a_run_goes_on_where_it_stopped_and_mixes_nothing(ready):
    _, out = ready
    n = Counter()

    def answer(text, form, attempt):
        n[text] += 1
        return invented(text, form, 2)
    left = iter([False, False, False, True])
    assert Run.run(out, Run.StandIn(answer), stop=lambda: next(left), say=QUIET) == "stopped"
    with pytest.raises(SystemExit, match="not finished"):
        S.early(out, rehearsal=True)
    assert Run.run(out, Run.StandIn(answer), stop=lambda: False, say=QUIET) == "done"
    asked = sum(bool(p["items"]) for p in load(out / "packets.json"))
    assert len(list((out / "answers" / "B").glob("*.json"))) == len(list((out / "answers" / "C").glob("*.json"))) == 6
    assert len(n) == asked
    other = Run.StandIn(answer)
    other.about = lambda: {"model": "another", "digest": "x"}
    with pytest.raises(SystemExit, match="refusing to mix"):
        Run.run(out, other, say=QUIET)


def test_changed_packets_are_refused(ready):
    _, out = ready
    (out / "packets.json").write_text((out / "packets.json").read_text(encoding="utf-8").replace("lantern", "candle"), encoding="utf-8")
    with pytest.raises(SystemExit, match="not the frozen file"):
        Run.run(out, Run.StandIn(invented), say=QUIET)


# ---------------------------------------------------------------- report and score
@pytest.fixture
def done(ready):
    _, out = ready
    broken = "KXTINTAX"

    def answer(text, form, attempt):
        return "broken" if "tin tax by" in text else invented(text, form, 7)
    assert Run.run(out, Run.StandIn(answer), stop=lambda: False, say=QUIET) == "done"
    return out


def test_the_report_counts_everything_and_the_failure_counts_as_the_formula(done):
    from implied.local30b.report import page
    n = S.counts(done)
    for arm in "BC":
        assert n[arm]["questions asked"] == n[arm]["forecasts produced"] == 6
        assert n[arm]["passed all checks"] + n[arm]["fallbacks"] == 6 and n[arm]["passed all checks"] == n[arm]["of these by the model"] + n[arm]["of these with an empty packet"]
    assert n["B"]["fallbacks"] >= 1 and n["B"]["second tries"] >= 1 and n["B"]["why"]
    html = page(done)
    assert "Rehearsal." in html and X.FALLBACK in html and "still closed" in html and "<script" not in html


def test_the_distances_are_the_projects_own():
    import random
    from implied.live import score as shared
    r = random.Random(1)
    for a, b in [(r.random(), r.random()) for _ in range(500)] + [(0, 1), (1, 0), (0.0005, 0.9995), (0.01, 0.99), (0.37, 0.37)]:
        assert S.kl(a, b) == pytest.approx(shared.kl(a, b), abs=1e-12) and S.brier(a, b) == pytest.approx(shared.brier(a, b), abs=1e-12)


def test_the_early_readout_is_right_and_is_read_once(done):
    from implied.live.score import kl
    out = S.early(done, rehearsal=True)
    price, qs = load(done / "HIDDEN" / "prices.json"), load(done / "questions.json")
    b = {t: load(done / "answers" / "B" / f"{t}.json")["p"] for t in price}
    want = sum(kl(price[q["ticker"]], b[q["ticker"]]) - kl(price[q["ticker"]], q["formula"]) for q in qs) / 6
    assert out["B minus A, KL"]["diff"] == pytest.approx(want) and out["questions"] == 6
    broken = next(q for q in qs if q["series"] == "KXTINTAX")
    assert b[broken["ticker"]] == broken["formula"]               # the fallback is in the score
    with pytest.raises(SystemExit, match="read once"):
        S.early(done, rehearsal=True)
    with pytest.raises(SystemExit, match="hidden prices were opened"):
        Run.run(done, Run.StandIn(invented), say=QUIET)


def test_a_rehearsal_never_opens_the_prices(done):
    for look in (lambda: S.early(done), lambda: S.final(done, date(2027, 4, 5))):
        with pytest.raises(SystemExit, match="invented by the stand-in"):
            look()
    assert not (done / "HIDDEN" / "OPENED.json").exists() and not (done / "HIDDEN" / "OUTCOMES_OPENED.json").exists()


def test_a_stored_forecast_that_its_answer_does_not_give_is_refused(done):
    f = next(p for p in (done / "answers" / "B").glob("*.json") if load(p)["status"] == "passed")
    r = load(f)
    f.write_text(json.dumps({**r, "p": r["p"] + 0.01}))
    (done / "answers" / "DONE.json").write_text(json.dumps({"answers_sha256": Run.answers_hash(done)}))
    with pytest.raises(SystemExit, match="not what its answer gives"):
        S.early(done, rehearsal=True)
    assert not (done / "HIDDEN" / "OPENED.json").exists()


def test_an_answer_changed_together_with_its_number_is_refused(done):
    f = next(p for p in (done / "answers" / "B").glob("*.json") if load(p)["status"] == "passed")
    r = load(f)
    f.write_text(json.dumps({**r, "tries": [{**r["tries"][-1], "reply": r["tries"][-1]["reply"] + " "}]}))
    with pytest.raises(SystemExit, match="changed after the run"):
        S.counts(done)
    with pytest.raises(SystemExit, match="changed after the run"):   # starting it again does not make the change good
        Run.run(done, Run.StandIn(invented), stop=lambda: False, say=QUIET)


@pytest.mark.parametrize("diff,hi,passed,ok", [(-0.06, -0.01, 95, True), (-0.05, -0.001, 90, True), (-0.049, -0.01, 95, False), (-0.06, 0.0, 95, False), (-0.06, -0.01, 89, False), (0.02, 0.05, 100, False)])
def test_the_decision_table(diff, hi, passed, ok):
    v = S.verdict({"diff": diff, "hi": hi}, passed, 100)
    assert v["earned one further proposal"] is ok and ("pauses" in v["says"]) is not ok


@pytest.mark.parametrize("n,mark", [(70, 63), (78, 71), (79, 72), (100, 90)])
def test_nine_in_ten_must_pass_rounded_up(n, mark):
    good = {"diff": -0.06, "hi": -0.01}
    assert S.verdict(good, mark, n)["earned one further proposal"] and not S.verdict(good, mark - 1, n)["earned one further proposal"]


def test_the_split_by_headline_and_the_cautions_stand_beside_the_result(done):
    from implied.local30b.report import page
    share = Counter(q["topic"] for q in load(done / "questions.json"))
    assert all(f"{k} {v} ({v / 6:.0%})" in page(done) for k, v in share.items())
    out = S.early(done, rehearsal=True)
    split = out["B minus A, KL, by evidence (description only)"]
    got = [x for x in split.values() if x]
    news = [p["ticker"] for p in load(done / "packets.json") if p["arm"] == "B" and any(x["kind"] == "headline" for x in p["items"])]
    price, own = load(done / "HIDDEN" / "prices.json"), {q["ticker"]: q["formula"] for q in load(done / "questions.json")}
    want = sum(S.kl(price[t], load(done / "answers" / "B" / f"{t}.json")["p"]) - S.kl(price[t], own[t]) for t in news) / len(news)
    assert split["with a headline"]["rows"] == len(news) and split["with a headline"]["diff"] == pytest.approx(want) != split["without"]["diff"]
    assert sum(x["rows"] for x in got) == 6 and sum(x["diff"] * x["rows"] for x in got) / 6 == pytest.approx(out["B minus A, KL"]["diff"])
    assert out["beside any result"] == S.BESIDE and "description only" in page(done) and "weak opponent" in page(done)


def test_outcomes_are_counted_early_and_scored_once_in_april(done):
    said = {"KXPARADEX-27-A": {"result": "yes", "at": "2027-02-20"}, "KXSNACK-27-A": {"result": "no", "at": "2027-02-12"}, "KXZEMBLA-27-A": {"result": "void", "at": "2027-02-12"}}
    with pytest.raises(SystemExit, match="not used up"):
        S.final(done, date(2027, 4, 5), rehearsal=True)
    assert not (done / "HIDDEN" / "OUTCOMES_OPENED.json").exists()
    n = S.log_outcomes(done, said.get)
    assert n["settled"] == 3 and n["void"] == 1 and set(n) == {"month", "settled", "of", "void"}
    with pytest.raises(SystemExit, match="until then only counts"):
        S.final(done, date(2027, 4, 4), rehearsal=True)
    out = S.final(done, date(2027, 4, 5), rehearsal=True)
    assert out["settled"] == 2 and out["B minus A, Brier"]["rows"] == 2
    with pytest.raises(SystemExit, match="read once"):
        S.final(done, date(2027, 4, 6), rehearsal=True)
