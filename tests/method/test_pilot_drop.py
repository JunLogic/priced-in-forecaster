"""D-90.1: the legacy M5 overlap drop (bank/pilot_drop.py) in the seal registry and the pilot quotas/draw."""

import json
from pathlib import Path

import pytest

from implied.method import seal, split
from implied.method.bank import pilot, pilot_drop
from tests.method.test_seal import _clusters, _jsonl, _rec, reg  # noqa: F401  (fixture)


def _m5_bank(tmp_path: Path, rows) -> Path:
    bank = tmp_path / "m5bank"
    _jsonl(bank / "tasks" / "forecast.jsonl", rows)
    return bank


def _m5_row(ev: str, ticker: str) -> dict:
    return {"task_id": f"forecast:kalshi:{ticker}:20261212T082147Z", "bank_id": "20261212T082147Z",
            "ticker": ticker, "market_id": f"kalshi:{ticker}", "event_ticker": ev, "mode": "forecast",
            "visible_price": 0.42}


def _write_drop(reg, doc) -> Path:
    p = reg["file"].parent / "pilot_drop_m5.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    cfg = json.loads(reg["cfg"].read_text(encoding="utf-8"))
    cfg["drop_files"] = {"eval/method_v1/pilot/pilot_drop_m5.json": seal._sha_file(p)}
    reg["cfg"].write_text(json.dumps(cfg), encoding="utf-8")
    seal._REG.clear()
    return p


def test_drop_names_whole_clusters_and_carries_no_price(reg, tmp_path):
    c0, c1 = reg["confirm"][0], reg["confirm"][1]
    # c0 overlaps by event, c1 by ticker (venue prefix normalised); an explore cluster overlaps by a twin event link
    e0 = reg["explore"][0]
    rows = [_m5_row(c0["event_ticker"], "OTHER-1"), _m5_row("UNRELATED", c1["ticker"]),
            _m5_row(e0["event_ticker"], "OTHER-2")]
    doc = pilot_drop.build_drop(_m5_bank(tmp_path, rows), reg["file"].parent)
    got = {x["cluster_id"] for x in doc["dropped"]}
    assert got == {c0["cluster_id"], c1["cluster_id"], e0["cluster_id"]}
    assert doc["counts"]["dropped_confirm_clusters"] == 2 and doc["counts"]["candidates_checked"] == 6
    pilot.check_no_prices(doc)
    assert "0.42" not in json.dumps(doc)


def test_seal_registry_skips_dropped_confirm_clusters(reg, tmp_path):
    """Failing first on 6d8a58f: without drop support an M5 record overlapping a confirm cluster is refused."""
    c0 = reg["confirm"][0]
    m5_rec = _rec(c0)
    f = _jsonl(tmp_path / "m5" / "records.jsonl", [m5_rec])
    from implied.method import schema
    with pytest.raises(seal.SealedContentError):
        list(schema.iter_jsonl(f))
    doc = pilot_drop.build_drop(_m5_bank(tmp_path, [_m5_row(c0["event_ticker"], c0["ticker"])]), reg["file"].parent)
    _write_drop(reg, doc)
    assert len(list(schema.iter_jsonl(f))) == 1  # the dropped cluster is no longer sealed
    # the other confirm clusters stay sealed
    f2 = _jsonl(tmp_path / "m5" / "other.jsonl", [_rec(reg["confirm"][1])])
    with pytest.raises(seal.SealedContentError):
        list(schema.iter_jsonl(f2))
    assert seal.registry()["files"].get("eval/method_v1/pilot/pilot_drop_m5.json")


def test_pinned_drop_file_changed_or_missing_refuses(reg, tmp_path):
    c0 = reg["confirm"][0]
    doc = pilot_drop.build_drop(_m5_bank(tmp_path, [_m5_row(c0["event_ticker"], "X-1")]), reg["file"].parent)
    p = _write_drop(reg, doc)
    p.write_text(json.dumps({**doc, "dropped": doc["dropped"] + [{"cluster_id": reg["confirm"][1]["cluster_id"]}]}),
                 encoding="utf-8")
    seal._REG.clear()
    with pytest.raises(seal.SealError, match="drop file"):
        seal.registry()
    p.unlink()
    seal._REG.clear()
    with pytest.raises(seal.SealError, match="drop file"):
        seal.registry()


def test_unpinned_drop_file_is_ignored_by_the_seal(reg, tmp_path):
    """Only a committed, pinned drop file un-seals: a stray file in the folder changes nothing."""
    c0 = reg["confirm"][0]
    doc = pilot_drop.build_drop(_m5_bank(tmp_path, [_m5_row(c0["event_ticker"], "X-1")]), reg["file"].parent)
    (reg["file"].parent / "pilot_drop_m5.json").write_text(json.dumps(doc), encoding="utf-8")
    seal._REG.clear()
    assert f"cl:{c0['cluster_id']}" in seal.registry()["keys"]


def test_quotas_do_not_count_dropped_clusters():
    cands = [{"stratum": pilot.THIN, "cluster_id": f"c{i}"} for i in range(34)]
    prior = [{"pull": 1, "candidates": cands}]
    q = pilot.quotas(prior, planned_pulls=2)
    q_drop = pilot.quotas(prior, planned_pulls=2, dropped={"c0", "c1", "c2"})
    assert q_drop["have_before"][pilot.THIN] == q["have_before"][pilot.THIN] - 3
    assert q_drop["have_before"]["clusters"] == q["have_before"]["clusters"] - 3
    assert q_drop["want"][pilot.THIN] == q["want"][pilot.THIN] + 3
    assert q_drop["dropped_clusters_excluded"] == 3


def test_frozen_items_block_m5_events_in_the_draw():
    from implied.method.bank import strata
    rows = [{"ticker": "M5EV-1", "event_ticker": "M5EV", "liquidity": strata.THIN},
            {"ticker": "FREE-1", "event_ticker": "FREE", "liquidity": strata.THIN},
            {"ticker": "LINKED-1", "event_ticker": "LINKED", "liquidity": strata.THIN}]
    links = {"M5EV-1": set(), "FREE-1": set(), "LINKED-1": {"event:M5EV"}}
    drops = [{"m5": {"events": ["M5EV"]}, "dropped": []}]
    picks, _ = pilot.draw_pilot(rows, {}, {pilot.THIN: 3}, 1, lambda r: links[r["ticker"]], lambda t: [],
                                pilot_drop.frozen_items(drops), say=lambda *a: None)
    assert [r["ticker"] for _, r, _ in picks] == ["FREE-1"]


def test_build_pilot_pull_applies_drop_files(tmp_path, monkeypatch):
    """End to end on the replayed fixture: a drop file in the candidate folder takes pull 1's clusters out of the
    quotas, its M5 events are never drawn by pull 2, and the pull records the drop it applied."""
    from implied.method.bank import kalshi_live
    from tests.method.test_pilot_sample import AS_OF, DAY, write_raw
    monkeypatch.setattr(pilot, "CANDIDATE_DIR", tmp_path / "no-committed-folder")
    cand = tmp_path / "cand"
    kw = dict(planned_pulls=2, total_questions=8, total_clusters=6, crypto_each=0, tune=frozenset(), say=lambda *a: None)
    doc1 = pilot.build_pilot_pull(tmp_path / "out", cand, as_of=AS_OF, seed=3,
                                  fetch=kalshi_live.ReplayFetcher(write_raw(tmp_path / "raw1")), **kw)
    first = doc1["candidates"][0]
    m5_rows = [_m5_row(first["event_ticker"], first["ticker"])]
    drop = pilot_drop.build_drop(_m5_bank(tmp_path, m5_rows), cand)
    assert first["cluster_id"] in {x["cluster_id"] for x in drop["dropped"]}
    dp = cand / "pilot_drop_m5.json"
    dp.write_text(json.dumps(drop), encoding="utf-8")
    pin = {dp.resolve(): seal._sha_file(dp)}  # only a pinned drop file steers the draw (re-review B-S1)
    monkeypatch.setattr(pilot_drop, "_pinned", lambda: pin)
    doc2 = pilot.build_pilot_pull(tmp_path / "out2", cand, as_of=AS_OF + DAY, seed=4,
                                  fetch=kalshi_live.ReplayFetcher(write_raw(tmp_path / "raw2", AS_OF + DAY)), **kw)
    assert doc2["quotas"]["dropped_clusters_excluded"] == drop["counts"]["dropped_clusters"]
    assert doc2["drop_files_applied"][0]["name"] == "m5"
    assert first["event_ticker"] not in {c["event_ticker"] for c in doc2["candidates"]}
    assert not (pilot_drop.overlap_keys(pilot_drop.m5_identities(_m5_bank(tmp_path, m5_rows)))
                & {k for c in doc2["candidates"] for k in seal._candidate_keys(c)})
