"""WS-8c: rule-based questions from resolved markets. Synthetic databases only; the last test reads the committed sample."""

import json
import sqlite3

import pytest

from implied.data.models import to_ts
from implied.forecaster.exclusions import load_exclusions
from implied.method import synthetic as S
from implied.method.bank import families

D = S.DAY
T0 = to_ts("2026-03-01")


def m(i, event, series=None, y=0, title=None, opened=T0, ended=T0 + 40 * D, **kw):
    return S.Market("kalshi", f"kalshi:{i}", event, series or event, kw.pop("category", "economics"), title or f"Will {i} happen?", "Rules.", opened, ended,
                    ended, y, kw.pop("value", ""), **kw)


def fam(event, relation, ids, strikes):
    return {"family_id": event, "event_ticker": event, "relation": relation, "members": ids, "labels": {}, "strikes": dict(zip(ids, strikes))}


def build(ms, fams, p=None):
    return S.make({x.id: x for x in ms}, fams, lambda i, ts: (p or {}).get(i, .5))


@pytest.mark.parametrize("relation, outcomes, want", [
    (families.LADDER_ABOVE, (1, 0), 1.0), (families.LADDER_ABOVE, (1, 1), 0.0), (families.LADDER_ABOVE, (0, 0), 0.0),
    (families.LADDER_BELOW, (0, 1), 1.0), (families.LADDER_BELOW, (1, 1), 0.0), (families.MUTUALLY_EXCLUSIVE, (0, 1), 1.0),
    (families.MUTUALLY_EXCLUSIVE, (0, 0), 0.0)])
def test_the_label_and_the_price_follow_the_template(relation, outcomes, want):
    a, b = m("a", "E", y=outcomes[0]), m("b", "E", y=outcomes[1])
    above = relation != families.LADDER_BELOW
    p = {a.id: .7, b.id: .2} if above else {a.id: .2, b.id: .7}
    rows, n = build([a, b], {"E": fam("E", relation, [a.id, b.id], [1, 2])}, p)
    (r,) = rows
    assert r["targets"][0] == {"kind": "outcome", "value": want, "source": "resolver"}
    assert r["targets"][1]["value"] == pytest.approx(.9 if relation == families.MUTUALLY_EXCLUSIVE else .5)
    first = r["question"].split('(1) "')[1][:6]
    if relation == families.LADDER_BELOW:                         # "before July" and not "before June"
        assert first == "Will b"
    elif relation == families.LADDER_ABOVE:
        assert first == "Will a"


def test_both_needs_two_events_of_different_series_and_gets_no_price():
    ms = [m("a", "E1", y=1), m("b", "E2", y=1), m("c", "E3", "E2"), m("d", "E4", category="politics")]
    rows, _ = build(ms, {})
    assert len(rows) == 1 and rows[0]["template"] == "both" and len(rows[0]["targets"]) == 1
    used = {e for r in rows for e in r["source_events"]}
    assert "E4" not in used and not {"E2", "E3"} <= used


def test_as_of_is_before_every_end_and_deadline_and_hidden_facts_stay_out():
    for k in range(30):
        early, dl = T0 + (5 + k % 7) * D, T0 + (4 + k % 5) * D
        a, b = m(f"a{k}", "E", ended=early, value="4.75"), m(f"b{k}", "E", deadline=dl)
        rows, n = build([a, b], {"E": fam("E", families.LADDER_ABOVE, [a.id, b.id], [1, 2])})
        for r in rows:
            at = to_ts(r["as_of"])
            assert T0 + D <= at <= early - D and at < dl and at % D == 0
            assert "4.75" not in json.dumps(r) and "ended" not in r and "close" not in json.dumps(r)
    a, b = m("a", "E", ended=T0 + D), m("b", "E")
    assert build([a, b], {"E": fam("E", families.LADDER_ABOVE, [a.id, b.id], [1, 2])})[1]["no_common_open_day_in_the_TRAIN_window"] == 1


@pytest.mark.parametrize("change, counter", [
    ({"title": "Was resolved early: will it rain?"}, "wording_speaks_of_a_settlement"), ({"title": "Will it rain this month?"}, "relative_date_in_title"),
    ({"y": 1}, "settlements_break_the_relation")])
def test_bad_pairs_are_dropped_and_counted(change, counter):
    a, b = m("a", "E"), m("b", "E", **change)
    rows, n = build([a, b], {"E": fam("E", families.LADDER_ABOVE, [a.id, b.id], [1, 2])})
    assert not rows and n[counter] == 1


def test_prices_that_break_the_relation_give_no_price_target_and_no_price_no_question():
    a, b = m("a", "E"), m("b", "E")
    f = {"E": fam("E", families.LADDER_ABOVE, [a.id, b.id], [1, 2])}
    assert len(build([a, b], f, {a.id: .2, b.id: .6})[0][0]["targets"]) == 1
    assert S.make({x.id: x for x in (a, b)}, f, lambda i, ts: None)[1]["no_price_at_as_of"] == 1


def test_the_choice_does_not_depend_on_price_or_outcome():
    ids = [f"x{i}" for i in range(6)]
    f = {"E": fam("E", families.MUTUALLY_EXCLUSIVE, [f"kalshi:{i}" for i in ids], [])}
    got = {(tuple(r["source_markets"]), r["as_of"]) for win in ids
           for r in build([m(i, "E", y=int(i == win)) for i in ids], f, {f"kalshi:{i}": .1 + .1 * (i == win) for i in ids})[0]}
    assert len(got) == 1


def test_questions_that_share_an_event_are_one_cluster():
    ms = [m("a", "E1", y=1), m("b", "E1"), m("c", "E2")]
    rows, _ = build(ms, {"E1": fam("E1", families.LADDER_ABOVE, ["kalshi:a", "kalshi:b"], [1, 2])})
    assert {r["template"] for r in rows} == {"between", "both"} and len({r["cluster"] for r in rows}) == 1


def test_excluded_ids_are_dropped_before_a_settlement_is_read(tmp_path, monkeypatch):
    listed = sorted(load_exclusions().kalshi_events)[0]
    db = tmp_path / "k.db"
    con = sqlite3.connect(db)
    con.executescript("CREATE TABLE markets (id TEXT, title TEXT, rules TEXT, category TEXT, open_time INTEGER, series_ticker TEXT, event_ticker TEXT, "
                      "raw TEXT, d32_split TEXT); CREATE TABLE ingest_candle_status (market_id TEXT, status TEXT);")
    for i, (event, split) in enumerate(((listed, "train"), ("KXT", "train"), ("KXP", "train"), ("KXOK", "train"), ("KXVAL", "val"))):
        con.execute("INSERT INTO markets VALUES (?,?,?,?,?,?,?,?,?)", (f"kalshi:{event}-{i}", "t", "r", "economics", T0, event, event, "{}", split))
        con.execute("INSERT INTO ingest_candle_status VALUES (?, 'ok')", (f"kalshi:{event}-{i}",))
    con.commit()
    con.close()
    asked = []

    class Scorer:
        def __init__(self, db):
            pass

        def record(self, mid):
            asked.append(mid)
    monkeypatch.setattr(S, "KalshiScorer", Scorer)
    n = S.load_kalshi(db, frozenset({"KXT"}), frozenset({"KXP"}))[2]
    assert asked == ["kalshi:KXOK-3"] and n["test_only_D54"] == n["kalshi_TUNE_split"] == n["pilot_candidate_event"] == 1


def test_verify_refuses_what_the_builder_must_never_write():
    rows, _ = build([m("a", "E"), m("b", "E")], {"E": fam("E", families.LADDER_ABOVE, ["kalshi:a", "kalshi:b"], [1, 2])})
    assert S.verify(rows, frozenset())["rows"] == 1
    listed = sorted(load_exclusions().kalshi_events)[0]
    for bad in ({"source_events": [listed]}, {"source_events": ["TUNE"]}, {"as_of": "2026-08-25T00:00:00Z"}, {"resolved_at": "2026-09-01T00:00:00Z"},
                {"as_of": rows[0]["resolved_at"]}, {"source_markets": [f"kalshi:{listed}-X"]}, {"evaluation_only": True}):
        with pytest.raises((ValueError, PermissionError)):
            S.verify([{**rows[0], **bad}], frozenset({"TUNE"}))


def test_the_committed_sample_and_manifest():
    d = S.br.ROOT / "eval" / "method_v1" / "synthetic"
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    rows = [json.loads(x) for x in (d / "sample.jsonl").read_text(encoding="utf-8").split("\n") if x]
    assert len(rows) == 30 and man["summary"]["n"] > 1000 and man["version"] == S.SYNTHETIC_VERSION
    assert S.verify(rows, S.tune_events() | S.pilot_events())["rows"] == 30
    assert all(t["source"] in ("resolver", "market_snapshot") for r in rows for t in r["targets"])


def test_a_wrong_pilot_folder_does_not_lift_the_exclusion(tmp_path):
    with pytest.raises(ValueError, match="no pilot candidates"):
        S.pilot_events(tmp_path)
