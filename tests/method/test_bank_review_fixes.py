"""The M2 review's cases (REVIEW_method_m1_m5.md): twins, clusters, deadlines, replays, edited banks, training guard."""

import copy
import json
from pathlib import Path

import pytest

from implied.forecaster.world import LeakError
from implied.method import chain, trainable
from implied.method.bank import kalshi_live, question, sample, strata, tasks, twins
from implied.method.bank.tasks import FORECAST, HIDDEN_PRICE, STALE_ANCHOR

FX = json.loads((Path(__file__).parent / "fixtures" / "bank" / "kalshi_fixture.json").read_text(encoding="utf-8"))
AS_OF = FX["as_of"]


def market(ticker, title, sub, bid, ask, rules, **kw):
    return {**copy.deepcopy(FX["pages"][0]["events"][0]["markets"][0]), "ticker": ticker, "title": title,
            "yes_sub_title": sub, "no_sub_title": sub, "rules_primary": rules, "rules_secondary": "",
            "yes_bid_dollars": bid, "yes_ask_dollars": ask, "can_close_early": False, "early_close_condition": "",
            "close_time": "2027-01-01T04:59:00Z", "latest_expiration_time": "2027-01-08T15:00:00Z",
            "open_interest_fp": "9000.00", **kw}


def event(ticker, title, markets, exclusive=False):
    return {"event_ticker": ticker, "series_ticker": "KXPOLX", "title": title, "sub_title": "",
            "mutually_exclusive": exclusive, "category": "", "settlement_sources": [],
            "markets": [{**m, "event_ticker": ticker} for m in markets]}


OUT = "Will {} {} as White House Communications Director before Jan 1, 2027?"
# the review's pair: KXTRUMPADMINLEAVE-26JUN-SCHE (0.295) and KXCHEUNGOUT-26DEC-27JAN01 (0.285)
LEAVE = event("KXADMINLEAVE-26DEC31", "Who will leave the administration before 2027?", [
    market("KXADMINLEAVE-26DEC31-SDOE", OUT.format("Sam Doering", "be out"), "Sam Doering", "0.2900", "0.3000",
           "If Sam Doering leaves as White House Communications Director before Jan 1, 2027, then the market resolves to Yes."),
    market("KXADMINLEAVE-26DEC31-KHAL", "Will Kit Hallam be out as Budget Director before Jan 1, 2027?", "Kit Hallam",
           "0.0500", "0.0600", "If Kit Hallam leaves as Budget Director before Jan 1, 2027, then the market resolves to Yes.")])
OUTEV = event("KXDOERINGOUT-26DEC", "Sam Doering out as White House Communications Director?", [
    market("KXDOERINGOUT-26DEC-27JAN01", OUT.format("Sam Doering", "leave"), "Before Jan 1, 2027", "0.2800", "0.2900",
           "If Sam Doering leaves as White House Communications Director before Jan 1, 2027, then the market resolves to Yes."),
    market("KXDOERINGOUT-26DEC-27JAN15", OUT.format("Sam Doering", "leave").replace("Jan 1", "Jan 15"),
           "Before Jan 15, 2027", "0.5100", "0.5200",
           "If Sam Doering leaves as White House Communications Director before Jan 15, 2027, then the market resolves to Yes.",
           close_time="2027-01-15T04:59:00Z")])


def make_raw(d: Path, extra=(LEAVE, OUTEV), pull_file=True) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    pages = [*FX["pages"][:-1], {**FX["pages"][-1], "events": [*FX["pages"][-1]["events"], *extra]}]
    (d / "kalshi_series.json").write_text(json.dumps(FX["series"]), encoding="utf-8")
    for i, p in enumerate(pages, 1):
        (d / f"kalshi_events_{i:05d}.json").write_text(json.dumps(p), encoding="utf-8")
    for t, c in FX["candles"].items():
        (d / f"candles_{t}.json").write_text(json.dumps(c), encoding="utf-8")
    if pull_file:
        (d / kalshi_live.PULL_FILE).write_text(json.dumps({"as_of": AS_OF, "bank_id": "x"}), encoding="utf-8")
    return d


def rows_of(raw):
    return kalshi_live.pull(kalshi_live.ReplayFetcher(raw), now=AS_OF, say=lambda *a: None)[0]


def build(tmp_path, name="bank", raw=None, chain_path=None, n=None, as_of=AS_OF, seed=3):
    return sample.build_bank(tmp_path / name, as_of=as_of, seed=seed, chain_path=chain_path, say=lambda *a: None,
                             fetch=kalshi_live.ReplayFetcher(raw or make_raw(tmp_path / "raw_in")),
                             n=n or {HIDDEN_PRICE: 20, STALE_ANCHOR: 0, FORECAST: 4})


# ------------------------------------------------------------------ M2-S1 twins
def test_twin_in_another_event_is_denied_and_its_price_is_protected(tmp_path):
    m = build(tmp_path)
    targets = {t["ticker"]: t for t in tasks.read_targets(m["out"])}
    views = {v["ticker"]: v for v in tasks.read_tasks(m["out"])}
    tk = next(t for t in targets if t in ("KXADMINLEAVE-26DEC31-SDOE", "KXDOERINGOUT-26DEC-27JAN01",
                                          "KXDOERINGOUT-26DEC-27JAN15"))
    other = {"KXADMINLEAVE-26DEC31-SDOE": ("KXDOERINGOUT-26DEC-27JAN01", 0.285)}.get(
        tk, ("KXADMINLEAVE-26DEC31-SDOE", 0.295))
    assert targets[tk]["twin_snapshot"][other[0]] == pytest.approx(other[1])
    assert other[0] in views[tk]["denied_tickers"] and "twin_snapshot" not in views[tk]
    assert m["tasks_with_twins"] >= 1 and tasks.check_bank(m["out"])["ok"]


def test_twin_rule_on_the_reviewed_pair_and_its_neighbours(tmp_path):
    ix = twins.TwinIndex(rows_of(make_raw(tmp_path / "r")))
    tw = ix.twin_prices("KXADMINLEAVE-26DEC31-SDOE")
    assert tw["KXDOERINGOUT-26DEC-27JAN01"] == pytest.approx(0.285)
    assert set(tw) == {"KXDOERINGOUT-26DEC-27JAN01", "KXDOERINGOUT-26DEC-27JAN15"}  # no same-event, no other person
    assert "KXADMINLEAVE-26DEC31-SDOE" in ix.twins("KXDOERINGOUT-26DEC-27JAN01")
    assert ix.twins("KXADMINLEAVE-26DEC31-KHAL") == {}


def test_twins_need_the_same_condition_and_a_comparable_strike():
    def r(t, title, floor=None, close=AS_OF + 40 * 86400):
        return {"ticker": t, "event_ticker": t.rsplit("-", 1)[0], "market_title": title, "event_title": title,
                "yes_sub_title": "", "rules_primary": "", "floor_strike": floor, "price": 0.5, "close_time": close,
                "category": "politics"}
    rows = [r("A-1", "Will output growth in Ruritania exceed the mark?", 2.0),
            r("B-1", "Will output growth in Ruritania exceed the mark?", 2.2),
            r("C-1", "Will output growth in Ruritania exceed the mark?", 6.0),  # another rung: not comparable
            r("D-1", "Will nominal output growth in Ruritania exceed the mark?", 2.0),  # another measure
            r("E-1", "Will output growth in Ruritania exceed the mark?", 2.0, AS_OF + 400 * 86400)]  # another year
    rows += [r(f"Z{i}-1", f"Will item{i} of list{i} pass vote{i}?") for i in range(30)]
    assert set(twins.TwinIndex(rows).twins("A-1")) == {"B-1"}
    many = rows + [r(f"B-{i}", "Will output growth in Ruritania exceed the mark?", 2.0 + i / 100) for i in range(2, 9)]
    assert list(twins.TwinIndex(many).twins("A-1")) == ["B-2", "B-3", "B-4", "B-5"]  # the nearest rungs, capped


def test_guard_refuses_a_twin_price_and_check_needs_the_twin_denied(tmp_path):
    m = build(tmp_path)
    out = Path(m["out"])
    tg = next(t for t in tasks.read_targets(out) if t["twin_snapshot"] and t["mode"] == HIDDEN_PRICE)
    twin, price = next((t, p) for t, p in tg["twin_snapshot"].items() if p not in (tg["snapshot"]["price"],))
    p = out / "tasks" / "hidden_price.jsonl"
    views = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
    v = next(v for v in views if v["task_id"] == tg["task_id"])
    with pytest.raises(LeakError):
        tasks.check_agent_view({**v, "instructions": v["instructions"] + f" Seen elsewhere: {price}."}, v["mode"],
                               tasks.protected_prices(tg["snapshot"], tg["twin_snapshot"], v["mode"]))
    v["denied_tickers"].remove(twin)
    p.write_text("\n".join(json.dumps(x) for x in views) + "\n", encoding="utf-8")
    assert any("twins missing from denied_tickers" in x for x in tasks.check_bank(out)["problems"])


# ------------------------------------------------------------------ M2-S2 clusters
def test_a_cluster_serves_one_mode_with_at_most_two_questions(tmp_path):
    m = build(tmp_path)
    by_cluster = {}
    for t in tasks.read_targets(m["out"]):
        assert f"event:{t['event_ticker']}" in t["cluster_links"]
        by_cluster.setdefault(t["cluster_id"], []).append(t)
    assert all(len(v) <= 2 and len({t["mode"] for t in v}) == 1 for v in by_cluster.values())
    events = {t["event_ticker"] for t in tasks.read_targets(m["out"])}
    assert m["events"] == len(events) and m["clusters"] == len(by_cluster)
    assert tasks.read_targets(m["out"]) and not any("cluster" in json.dumps(v) for v in tasks.read_tasks(m["out"]))


def test_draw_caps_linked_events_like_one_event():
    rows = [{"ticker": f"E{e}-M{i}", "market_id": f"kalshi:E{e}-M{i}", "event_ticker": f"E{e}", "stratum": s,
             "close_time": AS_OF + 60 * 86400, "open_time": AS_OF - 90 * 86400, "price": 0.5}
            for e in range(6) for i, s in enumerate((strata.LIQUID, strata.LIQUID, strata.THIN))]
    links = lambda r: [f"event:{r['event_ticker']}"] + (["who:x"] if r["event_ticker"] in ("E0", "E1", "E2") else [])
    n = {HIDDEN_PRICE: 5, STALE_ANCHOR: 0, FORECAST: 10}
    picks, rep = sample.draw(rows, AS_OF, 1, n, links_fn=links, say=lambda *a: None)
    who = [(m, r["ticker"]) for m, r, _ in picks if r["event_ticker"] in ("E0", "E1", "E2")]
    assert len(who) <= 2 and len({m for m, _ in who}) <= 1
    assert rep[HIDDEN_PRICE]["clusters"] + rep[FORECAST]["clusters"] <= 4
    free, _ = sample.draw(rows, AS_OF, 1, n, say=lambda *a: None)
    assert len([1 for _, r, _ in free if r["event_ticker"] in ("E0", "E1", "E2")]) > 2  # without links: no cap


def test_assign_clusters_is_transitive_over_the_bank_and_pools_banks():
    item = lambda e, *links: {"event_ticker": e, "cluster_links": [f"event:{e}", *links]}
    ids = twins.assign_clusters([item("A", "event:B"), item("B"), item("C", "who:x"), item("D", "who:x", "event:Z"),
                                 item("E", "event:Z")])
    assert ids == ["cluster:A", "cluster:A", "cluster:C", "cluster:C", "cluster:E"]  # an event outside links nobody
    assert twins.assign_clusters([{"event_ticker": "A"}, {"event_ticker": "A"}]) == ["cluster:A"] * 2


# ------------------------------------------------------------------ M2-S4 deadline
def test_deadline_is_the_close_when_the_wording_states_a_later_date():
    row = {"market_title": "Who will run for the party's nomination in 2028?", "yes_sub_title": "Sam Doering",
           "rules_primary": "If Sam Doering announces a run before Jan 1, 2028, then the market resolves to Yes.",
           "event_ticker": "KXRUN-28", "open_time": AS_OF - 86400, "close_time": 1830315540}  # 2028-01-01T04:59Z
    stated = question.deadline_of({**row, "close_time": None})
    assert stated[0] == "2028-12-31"  # what bank-v0.2 told the agent: a year too late
    d, src = question.deadline_of(row)
    assert d == "2028-01-01" and src.startswith("close_time (before the stated 2028-12-31, wording:")
    later = question.deadline_of({**row, "close_time": 1830315540 + 800 * 86400})
    assert later == stated  # the stated deadline when it comes first
    assert question.deadline_of({"market_title": "Will it?", "close_time": 1830315540}) == ("2028-01-01", "close_time")


# ------------------------------------------------------------------ M2-S5 replays
def test_replay_refuses_another_as_of_and_a_second_chain_entry(tmp_path):
    raw, c = make_raw(tmp_path / "raw_in"), tmp_path / "c.jsonl"
    with pytest.raises(ValueError, match="pulled at"):
        build(tmp_path, "wrong", raw, as_of=AS_OF - 5 * 86400)
    assert not (tmp_path / "wrong").exists()
    m = build(tmp_path, "one", raw, c)
    rows = chain.verify(c)["rows"]
    with pytest.raises(ValueError, match="already holds"):
        build(tmp_path, "two", raw, c)
    assert chain.verify(c)["rows"] == rows
    assert kalshi_live.raw_as_of(Path(m["out"]) / "raw") == AS_OF
    with pytest.raises(chain.ChainError, match="already in the chain"):
        chain.Chain(c).append_many([("snapshot", {}, next(chain.entries(c))["key"])], unique_keys=True)


def test_cli_replay_takes_the_pulls_own_as_of(tmp_path, capsys):
    raw = make_raw(tmp_path / "raw_in")
    args = ["--from-raw", str(raw), "--out", str(tmp_path / "b"), "--chain", "none", "--n-hidden", "2", "--no-stale"]
    with pytest.raises(SystemExit):
        sample.cli_main([*args, "--as-of", str(AS_OF - 5 * 86400)])
    with pytest.raises(SystemExit):  # nothing says when this folder was pulled
        sample.cli_main([args[0], str(make_raw(tmp_path / "bare", pull_file=False)), *args[2:]])
    capsys.readouterr()
    assert sample.cli_main(args) == 0
    assert json.loads(capsys.readouterr().out)["bank_id"] == sample.bank_id_for(AS_OF)


# ------------------------------------------------------------------ M2-S7 edited banks
def test_check_finds_an_edited_label_a_repeated_line_and_a_changed_file(tmp_path, capsys):
    c = tmp_path / "c.jsonl"
    out = Path(build(tmp_path, chain_path=c)["out"])
    r = tasks.check_bank(out)
    assert r["ok"] and r["files_check"] == "passed (4 files)" and r["labels_check"].startswith("passed")
    p = out / "targets" / "targets.jsonl"
    body = p.read_text(encoding="utf-8")
    rows = [json.loads(x) for x in body.splitlines()]
    i = next(i for i, t in enumerate(rows) if t["mode"] == HIDDEN_PRICE)

    def write(rs):
        p.write_text("\n".join(json.dumps(x, ensure_ascii=False, sort_keys=True) for x in rs) + "\n", encoding="utf-8",
                     newline="\n")
        return tasks.check_bank(out)

    edited = copy.deepcopy(rows)
    edited[i]["targets"][0]["value"] = 0.11  # the review's edit
    probs = write(edited)["problems"]
    assert any("is not the snapshot price" in x for x in probs) and any("changed since the manifest" in x for x in probs)
    edited[i]["snapshot"]["price"] = 0.11  # consistent within the file: only the chain knows
    assert any("the chain says" in x for x in write(edited)["problems"])
    assert any("more than once" in x for x in write([*rows, rows[0]])["problems"])
    write(rows)
    assert p.read_text(encoding="utf-8") == body and tasks.cli_main(["check", str(out)]) == 0
    moved = tmp_path / "elsewhere.jsonl"
    c.rename(moved)
    assert "chain file not found" in tasks.check_bank(out)["labels_check"]
    assert tasks.cli_main(["check", str(out), "--chain", str(moved)]) == 0
    capsys.readouterr()


# ------------------------------------------------------------------ M2-S8 never training data
def test_bank_rows_are_refused_as_training_data(tmp_path):
    m = build(tmp_path)
    assert m["evaluation_only"] is True
    for rows in (tasks.read_tasks(m["out"]), tasks.read_targets(m["out"])):
        assert rows and all(r["evaluation_only"] is True for r in rows)
        with pytest.raises(trainable.EvaluationOnlyError):
            trainable.assert_trainable(rows)
    assert trainable.assert_trainable([{"as_of": "2026-11-30T23:59:59Z"}, {"as_of_ts": 1790000000}, '{"as_of": 1}']) == 3
    for bad in ({"as_of": "2026-12-01"}, {"as_of_ts": AS_OF}, {"as_of": "2026-01-01", "evaluation_only": True}, {"x": 1}):
        with pytest.raises(trainable.EvaluationOnlyError):
            trainable.assert_trainable([{"as_of": "2026-10-01"}, bad])


# ------------------------------------------------------------------ M2-N7 one bad row
@pytest.mark.parametrize("field,value", [("early_close_condition", "Closes early, see https://kalshi.com for details."),
                                         ("rules_secondary", "See kalshi.com/markets/kxdoering.")])
def test_a_row_that_links_to_a_market_site_is_dropped_not_fatal(tmp_path, field, value):
    bad = copy.deepcopy(LEAVE)
    bad["markets"][0].update({field: value, "can_close_early": True})
    m = build(tmp_path, raw=make_raw(tmp_path / "r", extra=(bad,)))
    assert m["filter"]["wording_links_market_site"] == 1
    assert "KXADMINLEAVE-26DEC31-SDOE" not in {t["ticker"] for t in tasks.read_targets(m["out"])}
