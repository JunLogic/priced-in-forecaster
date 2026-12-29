"""implied.method.bank.sample: filter, seeded draw, chain snapshots, D-54 guard, files (offline, replayed fixture)."""

import json
from pathlib import Path

import pytest

from implied.forecaster import exclusions
from implied.live.collect import kalshi_scope
from implied.method import chain
from implied.method.bank import kalshi_live, sample, strata, tasks
from implied.method.bank.tasks import FORECAST, HIDDEN_PRICE, STALE_ANCHOR

FX = json.loads((Path(__file__).parent / "fixtures" / "bank" / "kalshi_fixture.json").read_text(encoding="utf-8"))
AS_OF = FX["as_of"]


def write_raw(d: Path) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    (d / "kalshi_series.json").write_text(json.dumps(FX["series"]), encoding="utf-8")
    for i, p in enumerate(FX["pages"], 1):
        (d / f"kalshi_events_{i:05d}.json").write_text(json.dumps(p), encoding="utf-8")
    for t, c in FX["candles"].items():
        (d / f"candles_{t}.json").write_text(json.dumps(c), encoding="utf-8")
    (d / kalshi_live.PULL_FILE).write_text(json.dumps({"as_of": AS_OF, "bank_id": "x"}), encoding="utf-8")
    return d


def all_rows():
    scope = kalshi_scope(FX["series"])
    out = []
    for p in FX["pages"]:
        out += kalshi_live.rows_from_page(p, scope, AS_OF)[0]
    return out


def test_filter_drops_sports_d54_and_out_of_band():
    kept, f = sample.filter_rows(all_rows())
    tickers = {r["ticker"] for r in kept}
    assert "KXPOLSB-27" not in tickers and f["sports_fallback"] == 1 and f["sports_reasons"] == {"keyword:super bowl": 1}
    assert not any(t.startswith("CONTROLH-2028") for t in tickers) and f["d54_excluded"] == 2  # a real D-54 event
    assert "KXCLIM-27" not in tickers and f["out_of_band"] == 1
    assert "KXNBA-26DEC-LAL" not in tickers  # never in the rows: Sports category is out of the reader's scope
    s = {r["ticker"]: r["stratum"] for r in kept}
    assert s["KXPOLX-27-AL"] == s["KXPOLW-28"] == s["KXPOLV-27-SEC"] == strata.LIQUID
    assert s["KXECONY-27-T2"] == s["KXSCIZ-30-28"] == strata.THIN and s["KXPOLX-27-CA"] == strata.UNTRADED
    exclusions.check_rows([{"market_id": r["market_id"], "event": r["event_ticker"]} for r in kept], "test")


def synthetic(n_events=12, per=5, stratum=strata.LIQUID):
    return [{"ticker": f"E{e:02d}-M{i}", "market_id": f"kalshi:E{e:02d}-M{i}", "event_ticker": f"E{e:02d}",
             "stratum": stratum, "close_time": AS_OF + 60 * 86400, "open_time": AS_OF - 90 * 86400, "price": 0.5}
            for e in range(n_events) for i in range(per)]


def test_draw_caps_per_event_one_mode_per_event_and_is_seeded():
    rows = synthetic() + [{**r, "stratum": strata.THIN, "ticker": "T" + r["ticker"], "market_id": "kalshi:T" + r["ticker"],
                           "event_ticker": "T" + r["event_ticker"]} for r in synthetic(6, 3)]
    anchors = lambda r: {3: {"k_days": 3, "price": 0.4, "ts": AS_OF - 3 * 86400, "source": "mid"},
                         7: {"k_days": 7, "price": 0.3, "ts": AS_OF - 7 * 86400, "source": "mid"}}
    n = {HIDDEN_PRICE: 7, STALE_ANCHOR: 5, FORECAST: 5}
    picks, rep = sample.draw(rows, AS_OF, 1, n, per_event=2, anchor_fn=anchors, say=lambda *a: None)
    by_mode = {m: [r for mm, r, _ in picks if mm == m] for m in tasks.MODES}
    assert [len(by_mode[m]) for m in (HIDDEN_PRICE, STALE_ANCHOR, FORECAST)] == [7, 5, 5]
    assert rep[HIDDEN_PRICE]["events"] == 4 and rep[STALE_ANCHOR]["events"] == 3 and rep[FORECAST]["events"] == 3
    ev_mode = {}
    for m, r, _ in picks:
        assert ev_mode.setdefault(r["event_ticker"], m) == m  # one mode per event: families stay together
    counts = {}
    for _, r, _ in picks:
        counts[r["event_ticker"]] = counts.get(r["event_ticker"], 0) + 1
    assert max(counts.values()) <= 2
    assert all(r["stratum"] == strata.THIN for r in by_mode[FORECAST])
    assert all(a is not None and a["k_days"] in (3, 7) for m, _, a in picks if m == STALE_ANCHOR)
    assert sum(rep[STALE_ANCHOR]["k_counts"].values()) == 5
    again, _ = sample.draw(rows, AS_OF, 1, n, per_event=2, anchor_fn=anchors, say=lambda *a: None)
    other, _ = sample.draw(rows, AS_OF, 2, n, per_event=2, anchor_fn=anchors, say=lambda *a: None)
    key = lambda ps: [(m, r["ticker"]) for m, r, _ in ps]
    assert key(again) == key(picks) and key(other) != key(picks)


def test_draw_shortfall_and_anchor_errors():
    rows = synthetic(3, 2)

    def broken(r):
        raise RuntimeError("GET candles -> 404")

    picks, rep = sample.draw(rows, AS_OF, 5, {HIDDEN_PRICE: 2, STALE_ANCHOR: 10, FORECAST: 3}, anchor_fn=broken,
                             say=lambda *a: None)
    assert rep[HIDDEN_PRICE]["tasks"] == 2 and rep[STALE_ANCHOR]["tasks"] == 0
    assert rep[STALE_ANCHOR]["anchor_errors"] == 4 and rep[STALE_ANCHOR]["shortfall"] == 10
    assert rep[FORECAST]["shortfall"] == 3  # no thin rows at all
    _, rep2 = sample.draw(rows, AS_OF, 5, None, anchor_fn=None, say=lambda *a: None)
    assert rep2[STALE_ANCHOR]["tasks"] == 0 and rep2[STALE_ANCHOR]["anchor_requests"] == 0


def test_build_bank_end_to_end(tmp_path):
    raw = write_raw(tmp_path / "fixture_raw")
    chain_path = tmp_path / "chain" / "snapshots.jsonl"
    m = sample.build_bank(tmp_path / "bank", as_of=AS_OF, seed=3, fetch=kalshi_live.ReplayFetcher(raw),
                          chain_path=chain_path, n={HIDDEN_PRICE: 0, STALE_ANCHOR: 2, FORECAST: 4}, say=lambda *a: None)
    out = Path(m["out"])
    assert out.name == "20261212T060000Z" and (out / "manifest.json").exists()
    targets = tasks.read_targets(out)
    views = tasks.read_tasks(out)
    stale = [t for t in targets if t["mode"] == STALE_ANCHOR]
    # only KXPOLW-28 has candles; the other liquid events' anchors fail (counted, not fatal)
    assert [t["ticker"] for t in stale] == ["KXPOLW-28"] and stale[0]["anchor"]["k_days"] in (3, 7)
    assert m["draw"][STALE_ANCHOR]["anchor_errors"] >= 1
    fc = [t for t in targets if t["mode"] == FORECAST]
    assert len(fc) == 4 and {t["stratum"] for t in fc} == {"thin"}
    assert {t["event_ticker"] for t in fc} == {"KXECONY-27", "KXSCIZ-30"}
    assert {t["family_relation"] for t in fc} == {"ladder_above", "ladder_below"}
    # snapshots: one chain entry per task, pinned in the target
    ver = chain.verify(chain_path)
    assert ver["ok"] and ver["rows"] == len(targets) == len(views) == 5 and ver["kinds"] == {"snapshot": 5}
    entries = {e["key"]: e for e in chain.entries(chain_path)}
    for t in targets:
        e = entries[t["snapshot"]["key"]]
        assert e["seq"] == t["snapshot"]["chain_seq"] and e["row_hash"] == t["snapshot"]["chain_hash"]
        assert e["payload"]["price"] == t["snapshot"]["price"] and e["payload"]["mode"] == t["mode"]
    # D-54 guard passed and no sports / excluded / out-of-band market got in
    assert m["d54_guard"] == "passed"
    exclusions.check_rows(views + targets, "test")
    assert not {t["event_ticker"] for t in targets} & {"CONTROLH-2028", "KXPOLSB-27", "KXCLIM-27", "KXNBA-26DEC"}
    # the stale task shows its anchor and not p_t
    sv = next(v for v in views if v["mode"] == STALE_ANCHOR)
    assert "anchor" in sv and not tasks.find_prices(json.dumps({k: v for k, v in sv.items() if k != "anchor"}),
                                                    [0.405, 0.40, 0.41])
    # manifest: thresholds, distribution, raw hashes, files
    assert m["thresholds"]["LIQUID_MIN_VOLUME"] == strata.LIQUID_MIN_VOLUME
    assert m["distribution_all_priced_in_scope"]["strata"]["liquid"]["markets"] >= 6
    raw_manifest = json.loads((out / "raw" / "manifest.json").read_text())
    assert m["raw_files"] == 4 and "candles_KXPOLW-28.json" in raw_manifest
    import gzip, hashlib
    body = gzip.decompress((out / "raw" / "candles_KXPOLW-28.json.gz").read_bytes())
    assert hashlib.sha256(body).hexdigest().upper() == raw_manifest["candles_KXPOLW-28.json"]
    # the gzipped raw folder replays to the same bank
    again = sample.build_bank(tmp_path / "replay", as_of=AS_OF, seed=3, fetch=kalshi_live.ReplayFetcher(out / "raw"),
                              chain_path=None, n={HIDDEN_PRICE: 0, STALE_ANCHOR: 2, FORECAST: 4}, keep_raw=False,
                              say=lambda *a: None)
    tasks_only = lambda f: {k: v for k, v in f.items() if k.startswith("tasks/")}  # targets also pin chain refs
    assert tasks_only(again["files"]) == tasks_only(m["files"]) and again["raw_files"] == 0
    assert m["chain"]["appended"] == 5 and m["chain"]["verify"]["ok"]
    assert tasks.check_bank(out)["ok"]
    with pytest.raises(FileExistsError):  # a bank is never overwritten
        sample.build_bank(tmp_path / "bank", as_of=AS_OF, seed=3, fetch=kalshi_live.ReplayFetcher(raw),
                          chain_path=None, say=lambda *a: None)


def test_build_bank_hidden_and_determinism(tmp_path):
    raw = write_raw(tmp_path / "fixture_raw")
    ms = [sample.build_bank(tmp_path / f"bank{i}", as_of=AS_OF, seed=11, fetch=kalshi_live.ReplayFetcher(raw),
                            chain_path=None, n={HIDDEN_PRICE: 3, STALE_ANCHOR: 0, FORECAST: 1}, say=lambda *a: None)
          for i in range(2)]
    assert ms[0]["files"] == ms[1]["files"]  # same pull + seed -> byte-identical task and target files
    hidden = [t for t in tasks.read_targets(ms[0]["out"]) if t["mode"] == HIDDEN_PRICE]
    assert len(hidden) == 3 and {t["stratum"] for t in hidden} == {"liquid"}
    assert len({t["event_ticker"] for t in hidden}) == 2  # <= 2 per event
    assert ms[0]["chain"]["appended"] == 0 and ms[0]["chain"]["path"] is None


def test_cli_from_raw(tmp_path, capsys):
    raw = write_raw(tmp_path / "fixture_raw")
    rc = sample.cli_main(["--from-raw", str(raw), "--as-of", str(AS_OF), "--out", str(tmp_path / "b"),
                          "--chain", str(tmp_path / "c.jsonl"), "--seed", "4", "--n-hidden", "2", "--n-stale", "1",
                          "--n-forecast", "2"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["ok"] and out["seed"] == 4 and out["d54_guard"] == "passed"
    assert out["chain"]["verify"]["ok"]
    with pytest.raises(SystemExit):
        sample.cli_main(["--as-of", str(AS_OF)])  # a live pull's as_of is always now
    with pytest.raises(SystemExit):
        sample.cli_main(["--from-raw", str(raw), "--as-of", str(AS_OF - 1)])  # a replay keeps the original as_of


def test_seed_for_and_bank_id():
    assert sample.seed_for(AS_OF) == 20261212 and sample.bank_id_for(AS_OF) == "20261212T060000Z"


def test_denied_modes_skip_market_derived_and_every_mode_skips_passed_deadlines():
    base = synthetic(4, 2)
    fed = [{**r, "series_ticker": "KXFEDDECISION"} for r in base[:2]]  # event E00: priced by FedWatch
    fin = [{**r, "category": "financials"} for r in base[2:4]]  # event E01
    passed = [{**r, "market_title": "Will Chuong Vo win the 2026 CA-45 House election held Nov 3, 2026?",
               "event_ticker": r["event_ticker"]} for r in base[4:6]]  # event E02: deadline already passed
    ok = base[6:8]  # event E03
    rows = fed + fin + passed + ok
    assert sample.market_derived(fed[0]) and sample.market_derived(fin[0]) and not sample.market_derived(ok[0])
    assert sample.days_left(dict(passed[0]), AS_OF) < 0 < sample.days_left(dict(ok[0]), AS_OF)
    picks, rep = sample.draw(rows, AS_OF, 1, {HIDDEN_PRICE: 10, STALE_ANCHOR: 0, FORECAST: 0}, say=lambda *a: None)
    assert {r["event_ticker"] for _, r, _ in picks} == {"E03"}
    thin = [{**r, "stratum": strata.THIN} for r in rows]
    picks, _ = sample.draw(thin, AS_OF, 1, {HIDDEN_PRICE: 0, STALE_ANCHOR: 0, FORECAST: 10}, say=lambda *a: None)
    assert {r["event_ticker"] for _, r, _ in picks} == {"E00", "E01", "E03"}  # forecast keeps market-derived ones
