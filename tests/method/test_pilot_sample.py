"""implied.method.bank.pilot and implied.method.split (WS-4e): cluster cap, the 2028 race as one cluster, the split's
determinism and independence from pull membership, quotas, no prices in the committed list, the D-54 guard."""

import json
from pathlib import Path

import pytest

from implied.forecaster import exclusions
from implied.method import split as split_mod
from implied.method.bank import kalshi_live, pilot, strata, twins
from implied.method.bank.families import LADDER_ABOVE, OTHER

FX = json.loads((Path(__file__).parent / "fixtures" / "bank" / "kalshi_fixture.json").read_text(encoding="utf-8"))
AS_OF = FX["as_of"]
DAY = 86400


def write_raw(d: Path, as_of: int = AS_OF) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    (d / "kalshi_series.json").write_text(json.dumps(FX["series"]), encoding="utf-8")
    for i, p in enumerate(FX["pages"], 1):
        (d / f"kalshi_events_{i:05d}.json").write_text(json.dumps(p), encoding="utf-8")
    (d / kalshi_live.PULL_FILE).write_text(json.dumps({"as_of": as_of, "bank_id": "x"}), encoding="utf-8")
    return d


def row(ticker, event=None, liq=strata.THIN, title="", **kw):
    return {"ticker": ticker, "market_id": f"kalshi:{ticker}", "event_ticker": event or ticker.rsplit("-", 1)[0],
            "series_ticker": (event or ticker).split("-")[0], "category": "politics", "liquidity": liq,
            "market_title": title or f"Will {ticker} happen?", "event_title": title or f"{ticker} question",
            "close_time": AS_OF + 60 * DAY, **kw}


# ------------------------------------------------------------------ split
def test_split_is_deterministic_and_independent_of_membership():
    ids = [f"cluster:EV{i}" for i in range(400)]
    a = {c: split_mod.split_of(c) for c in ids}
    b = {c: split_mod.split_of(c) for c in reversed(ids[:57])}  # another "pull": a subset, another order
    assert all(a[c] == b[c] for c in b)
    assert split_mod.split_of("race:us-president-2028") == split_mod.split_of("race:us-president-2028")
    share = sum(v == split_mod.EXPLORE for v in a.values()) / len(a)
    assert 0.63 < share < 0.77  # 70/30 in expectation
    assert split_mod.split_counts(ids + ids[:10]) == {split_mod.EXPLORE: sum(v == "explore" for v in a.values()),
                                                      split_mod.CONFIRM: sum(v == "confirm" for v in a.values())}
    assert split_mod.SPLIT_SEED in split_mod.SPLIT_VERSION
    with pytest.raises(ValueError):
        split_mod.split_of("")


# ------------------------------------------------------------------ 2028 race = one cluster
RACE_ROWS = [
    ("KXPRESPERSON-28-JDV", "KXPRESPERSON-28", "2028 U.S. Presidential Election winner?", "J.D. Vance"),
    ("KXRPRESDELCOUNT-28VANCE-T500", "KXRPRESDELCOUNT-28VANCE", "How many pledged delegates will J.D. Vance win?", ""),
    ("KXDARKHORSENOMR-28", "KXDARKHORSENOMR-28", "Will a dark horse win the 2028 Republican nomination?", ""),
    ("KXPRESWINNERWOMAN-28", "KXPRESWINNERWOMAN-28", "Will a woman win the 2028 presidential election?", ""),
    ("KXPRESNOMD-28-GN", "KXPRESNOMD-28", "Who will be the Democratic presidential nominee in 2028?", "Gavin Newsom"),
]


@pytest.mark.parametrize("ticker,event,title,_", RACE_ROWS)
def test_the_2028_race_is_recognised(ticker, event, title, _):
    r = {"ticker": ticker, "event_ticker": event, "series_ticker": event.split("-")[0], "event_title": title,
         "market_title": title, "rules_primary": ""}
    assert twins._us_president_race(r) == "2028"


@pytest.mark.parametrize("event,title,market_title", [
    ("KXFUJIMORIOUT-26JUL", "Keiko Fujimori out as President of Peru?", "Before 2028"),
    ("KXGOVNOM-DED-28", "Delaware Democratic Governor nominee? (2028)", "Delaware Democratic Governor nominee"),
    ("KXPRESTAIWAN-28", "Taiwan presidential election winner?", "Taiwan presidential election winner"),
    ("KXELECTUKRAINE-30JAN01", "When will Ukraine hold a presidential election?", "Before 2028"),
    ("KXSENATENYD-28", "New York Democratic Senate nominee in 2028?", "AOC"),
])
def test_other_races_and_deadlines_are_not_the_2028_race(event, title, market_title):
    r = {"ticker": event + "-X", "event_ticker": event, "series_ticker": event.split("-")[0], "event_title": title,
         "market_title": market_title, "rules_primary": ""}
    assert twins._us_president_race(r) is None


def test_race_questions_of_different_events_form_one_cluster_with_real_links():
    rows = [{"ticker": t, "event_ticker": e, "series_ticker": e.split("-")[0], "event_title": title,
             "market_title": title, "yes_sub_title": sub, "rules_primary": "", "price": 0.4,
             "close_time": AS_OF + 700 * DAY, "category": "elections"} for t, e, title, sub in RACE_ROWS]
    rows += [{"ticker": f"Z{i}-1", "event_ticker": f"Z{i}", "series_ticker": f"Z{i}", "event_title": f"item{i} vote{i}",
              "market_title": f"Will item{i} of list{i} pass vote{i}?", "yes_sub_title": "", "rules_primary": "",
              "price": 0.5, "close_time": AS_OF + 60 * DAY, "category": "politics"} for i in range(30)]
    ix = twins.TwinIndex(rows)
    items = [{"event_ticker": r["event_ticker"], "cluster_links": ix.cluster_links(r)} for r in rows[:2]]
    assert all("race:us-president-2028" in x["cluster_links"] for x in items)
    assert pilot.pilot_cluster_ids(items) == ["race:us-president-2028"] * 2
    # the draw takes at most one race question from distinct events (a ladder pair of ONE event is the only double)
    elig = [{**r, "market_id": "kalshi:" + r["ticker"], "liquidity": strata.THIN} for r in rows]
    picks, rep = pilot.draw_pilot(elig, {}, {pilot.THIN: 30, "pairs": 5}, 1, ix.cluster_links, ix.twins)
    race = [p for p in picks if "race:us-president-2028" in p[2]]
    assert len(race) == 1 and rep[pilot.THIN]["skipped_linked_to_earlier"] >= len(RACE_ROWS) - 1
    # a later pull: every race question is blocked by the earlier one
    prior = [{"event_ticker": race[0][1]["event_ticker"], "cluster_links": sorted(race[0][2])}]
    again, _ = pilot.draw_pilot(elig, {}, {pilot.THIN: 30, "pairs": 5}, 2, ix.cluster_links, ix.twins, prior)
    assert not [p for p in again if "race:us-president-2028" in p[2]]
    assert not {p[1]["event_ticker"] for p in again} & {race[0][1]["event_ticker"]}


# ------------------------------------------------------------------ cluster cap, strata, quotas on synthetic data
def test_cluster_cap_pairs_only_in_ladders_and_quotas():
    rows, fams = [], {}
    for i in range(40):  # thin singletons, events 0-9 share a person (one cluster)
        rows.append(row(f"T{i}-A", liq=strata.THIN))
    for i in range(10):  # ladders with 3 rungs
        ev = f"L{i}"
        members = [f"{ev}-{k}" for k in range(3)]
        rows += [row(t, ev, liq=strata.THIN) for t in members]
        fams[ev] = {"relation": LADDER_ABOVE, "members": members}
    for i in range(20):  # liquid singletons, half with a twin
        rows.append(row(f"N{i}-A", liq=strata.LIQUID))
    fams["T5"] = {"relation": OTHER, "members": ["T5-A", "T5-B"]}  # an "other" family stays thin

    def links(r):
        e = r["event_ticker"]
        out = {f"event:{e}"}
        if e.startswith("T") and int(e[1:]) < 10:
            out.add("who:Same-Person")
        return sorted(out)

    def tw(t):
        return {"X-1": 0.5} if t.startswith("N") and int(t[1:].split("-")[0]) % 2 else {}

    want = {pilot.THIN: 12, pilot.LADDER: 6, pilot.NO_SIBLING: 6, "pairs": 2}
    picks, rep = pilot.draw_pilot(rows, fams, want, 7, links, tw)
    assert rep[pilot.THIN]["taken"] == 12 and rep[pilot.NO_SIBLING]["taken"] == 6
    assert rep[pilot.LADDER]["taken"] == 6 and rep[pilot.LADDER]["pairs"] == 2 and rep[pilot.LADDER]["clusters"] == 4
    same_person = [p for p in picks if "who:Same-Person" in p[2]]
    assert len(same_person) == 1  # ten events of one person: one cluster, one question
    assert all(not tw(p[1]["ticker"]) for p in picks if p[0] == pilot.NO_SIBLING)
    ids = pilot.pilot_cluster_ids([{"event_ticker": p[1]["event_ticker"], "cluster_links": sorted(p[2])} for p in picks])
    assert max(ids.count(c) for c in ids) == 2
    assert all(p[1]["event_ticker"].startswith("L") for p in picks if ids.count(ids[picks.index(p)]) == 2)
    # deterministic for a seed
    assert [p[1]["ticker"] for p in pilot.draw_pilot(rows, fams, want, 7, links, tw)[0]] == [p[1]["ticker"] for p in picks]
    # a shortfall is reported, not hidden
    _, rep2 = pilot.draw_pilot(rows, fams, {**want, pilot.NO_SIBLING: 50}, 7, links, tw)
    assert rep2[pilot.NO_SIBLING]["shortfall"] == 40
    # the cap is enforced on ids too
    with pytest.raises(RuntimeError):
        pilot.pilot_cluster_ids([{"event_ticker": "A", "cluster_links": ["who:x"]}] * 3)


def test_quotas_spread_what_is_missing_over_the_pulls_left():
    q1 = pilot.quotas([])
    assert q1["pull"] == 1 and q1["want"] == {pilot.THIN: 34, pilot.LADDER: 17, pilot.NO_SIBLING: 17,
                                              pilot.CRYPTO_EVENT: 2, pilot.CRYPTO_THRESHOLD: 2, "clusters": 50,
                                              "pairs": 17, "questions": 68}
    cands = ([{"stratum": pilot.THIN, "cluster_id": f"c{i}"} for i in range(34)]
             + [{"stratum": pilot.LADDER, "cluster_id": f"l{i // 2}"} for i in range(16)])
    q2 = pilot.quotas([{"pull": 1, "candidates": cands}])
    assert q2["pull"] == 2 and q2["have_before"]["pairs"] == 8 and q2["want"][pilot.THIN] == 33
    assert q2["want"][pilot.LADDER] == 17 and q2["want"][pilot.NO_SIBLING] == 25 and q2["want"]["clusters"] == 54


def test_base_stratum_order():
    assert pilot.base_stratum(row("A-1", liq=strata.UNTRADED), None, False) is None
    assert pilot.base_stratum(row("KXBTCMAX-1", category="crypto", floor_strike=100000), None, False) == pilot.CRYPTO_THRESHOLD
    assert pilot.base_stratum(row("KXTOKENLAUNCH-1", category="crypto", title="Will FELIX launch a token?"), None,
                              False) == pilot.CRYPTO_EVENT
    lad = {"relation": LADDER_ABOVE, "members": ["A-1", "A-2"]}
    assert pilot.base_stratum(row("A-1", liq=strata.LIQUID), lad, True) == pilot.LADDER
    assert pilot.base_stratum(row("A-1", liq=strata.THIN), lad, False) == pilot.THIN
    assert pilot.base_stratum(row("A-1", liq=strata.MIDDLE), None, False) == pilot.NO_SIBLING
    assert pilot.base_stratum(row("KXFED-1", liq=strata.LIQUID, category="financials"), None, False) is None


def test_check_no_prices():
    pilot.check_no_prices({"candidates": [{"ticker": "A", "cluster_id": "c", "split": "confirm"}]})
    for bad in ({"price": 0.4}, {"candidates": [{"visible_price": {}}]}, {"x": [{"targets": []}]}, {"bid": 0.1}):
        with pytest.raises(ValueError):
            pilot.check_no_prices(bad)


# ------------------------------------------------------------------ end to end on the replayed fixture
def test_build_pilot_pull_end_to_end_and_second_pull(tmp_path):
    cand = tmp_path / "cand"
    raw = write_raw(tmp_path / "raw1")
    kw = dict(planned_pulls=2, total_questions=8, total_clusters=6, crypto_each=0, tune=frozenset(), say=lambda *a: None)
    doc = pilot.build_pilot_pull(tmp_path / "out", cand, as_of=AS_OF, seed=3, fetch=kalshi_live.ReplayFetcher(raw), **kw)
    f = Path(doc["candidate_file"])
    assert f.name.startswith("pilot_pull_1_") and f.parent == cand
    saved = json.loads(f.read_text(encoding="utf-8"))
    pilot.check_no_prices(saved)  # no price, book, liquidity number or target anywhere in the committed file
    text = f.read_text(encoding="utf-8")
    for key in ('"price"', '"bid"', '"ask"', '"visible_price"', '"targets"', '"volume"', '"no_change"'):
        assert key not in text
    exclusions.check_rows([saved], "test")  # the D-54 guard passes on the committed file
    cands = saved["candidates"]
    assert cands and saved["counts"]["questions"] == len(cands)
    for c in cands:
        assert c["split"] == split_mod.split_of(c["cluster_id"]) and c["as_of"] == AS_OF
    ids = [c["cluster_id"] for c in cands]
    assert max(ids.count(c) for c in ids) <= pilot.PER_CLUSTER
    task_file = tmp_path / "out" / saved["pull_id"] / "tasks" / "forecast.jsonl"
    import hashlib
    assert hashlib.sha256(task_file.read_bytes()).hexdigest().upper() == saved["task_file_sha256"]
    # WS-7b: confirm tasks and targets are in the sealed store, not in the pull's bank
    from implied.method import seal
    conf = {c["task_id"] for c in cands if c["split"] == split_mod.CONFIRM}
    explore_ids = {json.loads(x)["task_id"] for x in task_file.read_text(encoding="utf-8").splitlines() if x.strip()}
    assert explore_ids == {c["task_id"] for c in cands} - conf
    sealed = seal.sealed_root() / "banks" / saved["pull_id"] / "targets" / "targets.jsonl"
    assert {json.loads(x)["task_id"] for x in sealed.read_text(encoding="utf-8").splitlines() if x.strip()} == conf
    assert hashlib.sha256(sealed.read_bytes()).hexdigest().upper() == saved["sealed_target_file_sha256"]
    # same UTC day: refused
    with pytest.raises((ValueError, FileExistsError)):
        pilot.build_pilot_pull(tmp_path / "out_b", cand, as_of=AS_OF + 3600, seed=3,
                               fetch=kalshi_live.ReplayFetcher(write_raw(tmp_path / "raw_b", AS_OF + 3600)), **kw)
    # a later day: only clusters not already in pull 1
    raw2 = write_raw(tmp_path / "raw2", AS_OF + DAY)
    doc2 = pilot.build_pilot_pull(tmp_path / "out2", cand, as_of=AS_OF + DAY, seed=4,
                                  fetch=kalshi_live.ReplayFetcher(raw2), **kw)
    assert doc2["pull"] == 2
    first = {c["event_ticker"] for c in cands}
    for c in doc2["candidates"]:
        assert c["event_ticker"] not in first
        assert c["cluster_id"] not in set(ids)
        assert not any(twins.linked(c["cluster_links"], p["cluster_links"], c["event_ticker"], p["event_ticker"])
                       for p in cands)
    # the earlier pull's file is never overwritten, and its splits are unchanged
    assert json.loads(f.read_text(encoding="utf-8")) == saved


def test_cli_routes_pilot_flag(tmp_path, capsys, monkeypatch):
    from implied.method.bank import sample
    raw = write_raw(tmp_path / "raw")
    seen = {}
    monkeypatch.setattr(pilot, "cli_main", lambda argv: seen.setdefault("argv", argv) and 0)
    sample.cli_main(["--pilot", "--from-raw", str(raw)])
    assert seen["argv"] == ["--from-raw", str(raw)]
