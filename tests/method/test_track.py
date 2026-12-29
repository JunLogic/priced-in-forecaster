"""The track-record batch (WORKLIST_dec21d): draw, freeze, resumable runs, the batch id in the log. Offline, under tmp_path."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import pytest

from implied.method.harness import scoreboard as B, track as T
from implied.method.harness.snapshot import Snapshot
from tests.method.test_harness import AS_OF, _row
from tests.method.test_scoreboard import _forecast

DAY = 86400
IN_WINDOW = 1799323200  # 2027-01-07 12:00 UTC


def _mk(ticker, event, series, category, title, close=IN_WINDOW, vol24=500.0, oi=3000.0, spread=0.04, volume=5000.0):
    r = _row(ticker, event, 3.0, 0.4, vol24=vol24, oi=oi, spread=spread, title=title, series=series)
    r.update(volume=volume, category=category, close_time=close, expiration_time=close, event_title=title,
             rules_primary=f"If {title} then the market resolves to Yes.")
    return r


def _snap(rows):
    events = {}
    for r in rows:
        events.setdefault(r["event_ticker"], {"event_ticker": r["event_ticker"], "series_ticker": r["series_ticker"],
                                              "title": r["title"], "sub_title": "", "mutually_exclusive": False,
                                              "category": r["category"], "tags": [], "settlement_sources": [], "markets": []})
    return Snapshot(rows, events, AS_OF, "fixture")


def _pair(prefix, category, title, **kw):
    """Two markets of one event (each is the other's sibling, so both have a related market)."""
    ev = f"KX{prefix}-27JAN07"
    return [_mk(f"{ev}-A", ev, f"KX{prefix}", category, title + " (a)", **kw),
            _mk(f"{ev}-B", ev, f"KX{prefix}", category, title + " (b)", **kw)]


@pytest.fixture(autouse=True)
def soon_after_the_snapshot(monkeypatch):
    """The fixtures' snapshot has a fixed date; the runs of these tests happen two hours after it."""
    monkeypatch.setattr(T, "_clock", lambda: datetime.fromtimestamp(AS_OF + 7200, timezone.utc), raising=False)


NO_EXCL = {"events": [], "series": [], "tickers": [], "sources": []}


def test_topics():
    assert T.topic_of({"category": "economics", "title": "Will CPI be above 3%?"}) == "economics"
    assert T.topic_of({"category": "politics", "title": "Will the Senate pass the bill?"}) == "politics"
    assert T.topic_of({"category": "politics", "title": "Will Russia and Ukraine sign a ceasefire?"}) == "geopolitics"
    assert T.topic_of({"category": "science and technology", "title": "Will Claude top the arena?"}) == "tech"
    assert T.topic_of({"category": "politics", "title": "Will a movie gross $1B at the box office?"}) == "culture"
    assert T.topic_of({"category": "climate and weather", "title": "Will it snow in Cleveland?"}) == "culture"


def test_eligibility_window_exclusions_and_related():
    rows = (_pair("CPIX", "economics", "Will test CPI be high")
            + _pair("LATE", "economics", "Will late data be high", close=IN_WINDOW + 40 * DAY)  # closes after 15 Jan
            + _pair("PILOT", "politics", "Will the pilot thing pass")
            + [_mk("KXLONE-27JAN07-A", "KXLONE-27JAN07", "KXLONE", "politics", "Will zzqx frobnicate wibble")]  # no related
            + _pair("UNTR", "politics", "Will an untraded thing pass", volume=0.0, vol24=0.0, oi=0.0, spread=0.9))
    excl = {**NO_EXCL, "series": ["KXPILOT"]}
    out, f = T.eligible(_snap(rows), excl)
    got = {r["ticker"] for r in out}
    assert got == {"KXCPIX-27JAN07-A", "KXCPIX-27JAN07-B"}
    assert f["eligibility"]["excluded"] == 2 and f["eligibility"]["window"] == 2
    assert all(r["_resolves_by"] == "2027-01-07" for r in out)


def test_a_sealed_unit_is_dropped_before_the_draw():
    rows = _pair("CPIX", "economics", "Will test CPI be high")
    reg = {"keys": {"ev:KXCPIX-27JAN07": "cl:x"}, "tasks": []}
    out, f = T.eligible(_snap(rows), NO_EXCL, reg=reg)
    assert out == [] and f["eligibility"]["sealed"] == 2


def test_exclusions_cover_pilot_live_pulls_m5_banks_and_demo(tmp_path):
    files = {
        T.PILOT_FILES[0]: {"candidates": [{"event_ticker": "KXP1-A", "series_ticker": "KXP1", "ticker": "KXP1-A-X",
                                           "cluster_id": "c1", "cluster_links": ["event:KXLINK-1"], "twin_events": ["KXTWIN-1"]}]},
        T.PILOT_FILES[1]: {"candidates": []}, T.PILOT_FILES[2]: {"candidates": []},
        T.LIVE_PULL_DIR + "pilot_pull_1_x.json": {"candidates": [{"event_ticker": "KXLIVE-A", "ticker": "KXLIVE-A-X",
                                                                  "cluster_id": "c2"}]},
        T.M5_FILE: {"m5": {"events": ["KXM5-E"]}},
    }
    for b in ("b1", "b2"):
        (tmp_path / "bench" / b).mkdir(parents=True)
        (tmp_path / "bench" / b / "tasks.json").write_text(json.dumps({"tasks": [
            {"event_ticker": f"KXB{b}-E", "series_ticker": f"KXB{b}", "ticker": f"KXB{b}-E-T"}]}), encoding="utf-8")
    (tmp_path / "demo" / "d1").mkdir(parents=True)
    (tmp_path / "demo" / "d1" / "record.json").write_text(json.dumps({"question": {"market_ticker": "KXDEMO-E-T",
                                                                                   "event_ticker": "KXDEMO-E"}}), encoding="utf-8")
    ex = T.exclusions(loader=lambda f: files[f], lister=lambda p: [T.LIVE_PULL_DIR + "pilot_pull_1_x.json"],
                      bench_root=tmp_path / "bench", banks=("b1", "b2"), demo=tmp_path / "demo")
    for e in ("KXP1-A", "KXLINK-1", "KXTWIN-1", "KXLIVE-A", "KXM5-E", "KXBb1-E", "KXBb2-E", "KXDEMO-E"):
        assert e in ex["events"], e
    assert {"KXP1", "KXLIVE", "KXM5", "KXBb1", "KXDEMO"} <= set(ex["series"])
    assert "KXDEMO-E-T" in ex["tickers"] and ex["_registry"]["keys"]  # some candidate is confirm under the split


def test_a_missing_bank_refuses_the_draw(tmp_path):
    with pytest.raises(SystemExit):
        T.exclusions(loader=lambda f: {"candidates": [], "m5": {"events": []}}, lister=lambda p: [],
                     bench_root=tmp_path, banks=("nope",), demo=tmp_path)


def test_draw_quotas_one_per_series_and_a_strata_mix():
    rows = []
    for g, cat, word in (("economics", "economics", "CPI"), ("politics", "politics", "Senate bill"),
                         ("geopolitics", "politics", "Russia sanctions"), ("tech", "science and technology", "AI model"),
                         ("culture", "climate and weather", "snow")):
        for i in range(8):
            deep = i % 2 == 0
            rows += _pair(f"{g[:3].upper()}{i}", cat, f"Will {word} {i} happen",
                          volume=10 ** 6 if deep else 5000.0, oi=10 ** 6 if deep else 300.0, spread=0.02 if deep else 0.08)
    bank = T.draw(_snap(rows), NO_EXCL, n=30)
    assert bank["n"] == 30 and bank["drawn_per_topic"] == T.QUOTAS
    assert len({q["series_ticker"] for q in bank["questions"]}) == 30
    strata = {q["stratum"] for q in bank["questions"]}
    assert "thin" in strata and strata & {"middle", "liquid"}
    assert [q["resolves_by"] for q in bank["questions"]] == sorted(q["resolves_by"] for q in bank["questions"])
    assert all("price" not in q for q in bank["questions"])  # the frozen file carries no price
    assert T.draw(_snap(rows), NO_EXCL, n=30)["questions"] == bank["questions"]  # seeded, repeatable


def test_a_short_group_gives_its_places_to_the_others():
    rows = []
    for i in range(12):
        rows += _pair(f"ECO{i}", "economics", f"Will CPI {i} rise")
    bank = T.draw(_snap(rows), NO_EXCL, n=10)
    assert bank["n"] == 10 and bank["drawn_per_topic"]["economics"] == 10


def _frozen(tmp_path, n=3):
    rows = []
    for i in range(n):
        rows += _pair(f"ECO{i}", "economics", f"Will CPI {i} rise")
    snap = _snap(rows)
    bank = T.draw(snap, NO_EXCL, n=n)
    bank["snapshot_path"] = "unused"
    folder = tmp_path / "batch"
    fr = T.freeze(folder, bank, "tr-test")
    return folder, fr, snap


def test_freeze_writes_the_hash_first_and_never_redraws(tmp_path):
    folder, fr, _ = _frozen(tmp_path)
    assert fr["questions_sha256"] == hashlib.sha256((folder / "questions.json").read_bytes()).hexdigest()
    with pytest.raises(SystemExit):
        T.freeze(folder, {"n": 0, "questions": [], "snapshot_path": "x"}, "tr-test")


def test_a_changed_questions_file_is_refused(tmp_path):
    folder, _, _ = _frozen(tmp_path)
    p = folder / "questions.json"
    p.write_text(p.read_text(encoding="utf-8").replace("CPI 0", "CPI 9"), encoding="utf-8")
    with pytest.raises(SystemExit):
        T.load_frozen(folder)


def _fake_forecast(calls):
    def f(snap, td, *, ticker, model, mode, record_id, counter, label):
        counter("step_e")
        calls.append((ticker, model, record_id, label))
        (td / "result.json").write_text(json.dumps({"status": "ok", "q": 0.3, "valid": True, "meta": {"wall_s": 1.0}}),
                                        encoding="utf-8")
        return {"status": "ok", "q": 0.3, "valid": True, "meta": {"wall_s": 1.0}}
    return f


def test_run_logs_with_the_batch_id_and_resumes(tmp_path, monkeypatch):
    folder, _, snap = _frozen(tmp_path)
    monkeypatch.setattr(T.S, "load", lambda p: snap)
    calls, logged = [], []
    log = lambda td, batch: logged.append((td.name, batch)) or {"ok": 1}  # noqa: E731
    r = T.run_batch(folder, "claude", max_runs=2, resume=False, forecast=_fake_forecast(calls), log=log, say=lambda m: None)
    assert r["ran"] == 2 and r["forecast_runs"] == 2 and len(calls) == 2  # the cap stops the third
    assert all(b == "tr-test" for _, b in logged) and "TRACK RECORD tr-test" in calls[0][3]
    with pytest.raises(SystemExit):  # an existing model folder needs --resume
        T.run_batch(folder, "claude", max_runs=5, resume=False, forecast=_fake_forecast(calls), log=log)
    r = T.run_batch(folder, "claude", max_runs=5, resume=True, forecast=_fake_forecast(calls), log=log, say=lambda m: None)
    assert r["ran"] == 1 and r["skipped"] == 2 and len(calls) == 3
    assert not (folder / "claude" / "runner.lock").exists()
    st = T.status(folder)["claude"]
    assert st["done"] == 3 and st["valid"] == 3 and st["mean_wall_s"] == 1.0


def test_a_second_runner_on_the_same_model_is_refused(tmp_path, monkeypatch):
    folder, _, snap = _frozen(tmp_path)
    monkeypatch.setattr(T.S, "load", lambda p: snap)
    (folder / "ollama_qwen3_30b-a3b").mkdir(parents=True)
    (folder / "ollama_qwen3_30b-a3b" / "runner.lock").write_text("1", encoding="utf-8")
    with pytest.raises(SystemExit):
        T.run_batch(folder, "ollama:qwen3:30b-a3b", 5, True, forecast=_fake_forecast([]), log=lambda *a: None, health=lambda: True)


def test_a_local_model_waits_while_the_gpu_is_busy(tmp_path, monkeypatch):
    folder, _, snap = _frozen(tmp_path, n=1)
    monkeypatch.setattr(T.S, "load", lambda p: snap)
    busy, slept = [True, True, False], []
    T.run_batch(folder, "ollama:qwen3:30b-a3b", 5, False, gpu_wait=True, gpu_check=lambda: busy.pop(0),
                sleep=slept.append, forecast=_fake_forecast([]), log=lambda *a: None, say=lambda m: None, health=lambda: True)
    assert slept == [60, 60] and busy == []


def test_a_local_batch_stops_when_ollama_is_down_and_records_nothing(tmp_path, monkeypatch):
    folder, _, snap = _frozen(tmp_path, n=2)
    monkeypatch.setattr(T.S, "load", lambda p: snap)
    calls = []
    r = T.run_batch(folder, "ollama:qwen3:30b-a3b", 5, False, forecast=_fake_forecast(calls), log=lambda *a: None,
                    say=lambda m: None, health=lambda: False)
    assert r["ran"] == 0 and calls == [] and T.status(folder)["ollama_qwen3_30b-a3b"]["done"] == 0
    assert not (folder / "ollama_qwen3_30b-a3b" / "runner.lock").exists()


def test_a_local_batch_stops_when_another_process_uses_the_gpu(tmp_path, monkeypatch):
    folder, _, snap = _frozen(tmp_path, n=3)
    monkeypatch.setattr(T.S, "load", lambda p: snap)
    calls, users = [], [None, {"pid": 4242, "pct": 85.0, "via": "test"}]
    r = T.run_batch(folder, "ollama:qwen3:30b-a3b", 5, False, forecast=_fake_forecast(calls), log=lambda *a: None,
                    say=lambda m: None, health=lambda: True, gpu_stop=True, other_gpu=lambda: users.pop(0))
    assert r["ran"] == 1 and len(calls) == 1 and users == []  # one question, then the game: stop, no waiting, no retry
    ev = [json.loads(x) for x in (folder / "ollama_qwen3_30b-a3b" / "attempts.jsonl").read_text().splitlines()]
    assert ev[-1]["event"] == "gpu_busy_stop" and ev[-1]["pid"] == 4242
    assert not (folder / "ollama_qwen3_30b-a3b" / "runner.lock").exists()


def test_the_gpu_check_ignores_ollama_and_needs_every_sample():
    slept = []
    assert T.other_gpu_user(by_process=lambda: {7: 95.0, 8: 3.0}, ollama_pids=lambda: {7}, sleep=slept.append) is None
    seq = iter([{9: 60.0}, {9: 70.0}, {9: 65.0}])
    got = T.other_gpu_user(by_process=lambda: next(seq), ollama_pids=lambda: set(), sleep=slept.append)
    assert got["pid"] == 9 and got["pct"] == 65.0 and slept == [3, 3]
    seq = iter([{9: 60.0}, {9: 5.0}])  # a short burst is not a game
    assert T.other_gpu_user(by_process=lambda: next(seq), ollama_pids=lambda: set(), sleep=lambda s: None) is None


def test_ollamas_model_runner_counts_as_ollama():
    # P86, 22 Dec: ollama serve runs the model in llama-server.exe; counting it as "another process" stopped the batch
    procs = [(29812, 33404, "ollama.exe"), (33404, 15936, "ollama app.exe"), (36316, 29812, "llama-server.exe"),
             (500, 36316, "conhost.exe"), (777, 1, "Game.exe")]
    assert T.ollama_family(procs) == {29812, 33404, 36316, 500}
    assert T.other_gpu_user(by_process=lambda: {36316: 90.0, 777: 2.0}, ollama_pids=lambda: T.ollama_family(procs),
                            sleep=lambda s: None) is None


def test_gpu_by_process_sums_engines_and_takes_the_busiest_type():
    class Out:
        returncode, stderr = 0, b""
        stdout = b"12 3d 30.5\n12 3d 20\n12 copy 10\n40 compute 7,5\nnoise\n"
    assert T.gpu_by_process(run=lambda *a, **k: Out()) == {12: 50.5, 40: 7.5}


def test_no_local_question_starts_near_the_stop_time(tmp_path, monkeypatch):
    from datetime import datetime, timedelta, timezone
    folder, _, snap = _frozen(tmp_path, n=3)
    monkeypatch.setattr(T.S, "load", lambda p: snap)
    now = datetime(2026, 12, 22, 10, 50, tzinfo=timezone.utc)
    calls = []
    r = T.run_batch(folder, "ollama:qwen3:30b-a3b", 5, False, forecast=_fake_forecast(calls), log=lambda *a: None,
                    say=lambda m: None, health=lambda: True, stop_by=now + timedelta(minutes=10), clock=lambda: now)
    assert r["ran"] == 0 and calls == []
    assert T.parse_stop_by("11:00", now=now.replace(hour=3)).hour == 11
    assert T.parse_stop_by("11:00", now=now.replace(hour=12)).day == 23


def test_a_crash_is_recorded_and_the_batch_goes_on(tmp_path, monkeypatch):
    folder, _, snap = _frozen(tmp_path)
    monkeypatch.setattr(T.S, "load", lambda p: snap)
    calls = []
    ok = _fake_forecast(calls)

    def f(snap, td, **kw):
        if not calls and not (folder / "claude" / "x").exists():
            (folder / "claude" / "x").mkdir()
            raise RuntimeError("boom")
        return ok(snap, td, **kw)
    r = T.run_batch(folder, "claude", 5, False, forecast=f, log=lambda *a: None, say=lambda m: None)
    assert r["ran"] == 3 and T.status(folder)["claude"]["statuses"].get("error") == 1


def test_the_log_line_carries_the_batch(tmp_path):
    _forecast(tmp_path / "f")
    e = B.append(tmp_path / "f", tmp_path / "log.jsonl", source="track-record", batch="tr-test")
    assert e["batch"] == "tr-test" and B.read_log(tmp_path / "log.jsonl")[0]["batch"] == "tr-test"
    _forecast(tmp_path / "g")
    assert "batch" not in B.append(tmp_path / "g", tmp_path / "log.jsonl")


def test_usage_stop_is_per_window():
    ev = lambda f, s: {"meta": {"calls": [{"rate_limit": {"unifiedWindows": {  # noqa: E731
        "five_hour": {"utilization": f}, "seven_day": {"utilization": s}}}}]}}
    assert T.usage_over(ev(0.27, 0.88)) == {}  # weekly 88% is below the worklist's 97% (stop at 95%)
    assert T.usage_over(ev(0.86, 0.5)) == {"five_hour": 0.86}
    assert T.usage_over(ev(0.2, 0.95)) == {"seven_day": 0.95}
    assert T.usage_over({"meta": {}}) == {}


def test_the_scoreboard_shows_the_batch_unresolved_with_a_timeline(tmp_path):
    folder, _, _ = _frozen(tmp_path / "skill" / "track_record", n=3)
    (tmp_path / "skill" / "track_record" / "batch").rename(tmp_path / "skill" / "track_record" / "batch-20261221")
    meta = B.batch_meta(tmp_path / "skill")
    assert list(meta) == ["tr-test"] and meta["tr-test"]["n"] == 3 and meta["tr-test"]["sha_ok"]
    meta = {"tr-20261221": meta["tr-test"]}
    rows = [{"batch": "tr-20261221", "ticker": q["ticker"], "status": "open", "model": "claude-sonnet-5-5", "valid": True,
             "question_id": "kalshi:" + q["ticker"], "time": "2026-12-21T10:00:00Z", "report": str(tmp_path / "r.html"),
             "question": q["title"], "q": 0.3, "p0": 0.4, "market_price": 0.35, "cluster": q["ticker"]}
            for q in meta["tr-20261221"]["questions"]]
    rep = B.summarise(rows, [])
    html = B.render(rep, tmp_path, meta)
    assert "Track record batch 21 Dec (n = 3 per model), unresolved" in html
    assert "3 of 3 questions forecast, 3 valid records" in html and "When the answers are due" in html
    assert html.count(": open</span>") == 3 and "2027-01-07" in html
    rows[0].update(status="resolved", outcome=1, resolved_at="2027-01-07T15:00:00Z", answer_by="Kalshi public API")
    html = B.render(B.summarise(rows, []), tmp_path, meta)
    assert "1 of 3 questions resolved" in html and ": YES</span>" in html


def test_a_changed_frozen_file_is_flagged_on_the_page(tmp_path):
    _frozen(tmp_path / "skill" / "track_record", n=2)
    p = tmp_path / "skill" / "track_record" / "batch" / "questions.json"
    p.write_text(p.read_text(encoding="utf-8") + " ", encoding="utf-8")
    meta = B.batch_meta(tmp_path / "skill")
    assert not meta["tr-test"]["sha_ok"]
    assert "changed after the freeze" in B.render(B.summarise([], []), tmp_path, meta)


def test_the_check_script_scores_and_registers_nothing():
    from pathlib import Path
    s = (Path(__file__).resolve().parents[2] / "scripts" / "skill" / "check_track_record.ps1").read_text(encoding="utf-8")
    assert "-m implied.method scoreboard" in s and "PricedInPilot*" in s
    assert "schtasks" not in s.lower() and "Register-ScheduledTask" not in s


# ---------------------------------------------------------------- review rb of PR #62 (23 Dec 2026)
def _go(folder, calls, now, **kw):
    return T.run_batch(folder, "claude", max_runs=9, resume=kw.pop("resume", False), forecast=_fake_forecast(calls),
                       log=lambda td, batch: {"ok": 1}, say=lambda m: None, clock=lambda: now, **kw)


def test_no_forecast_starts_after_its_market_closed(tmp_path, monkeypatch):
    """62-M1: Claude searches the live web, so a run after the close may read the answer."""
    folder, _, snap = _frozen(tmp_path)
    monkeypatch.setattr(T.S, "load", lambda p: snap)
    monkeypatch.setattr(T, "MAX_SNAPSHOT_AGE_H", 10**6)      # only the close decides here
    calls = []
    for late in (0, 3600):                                     # at the close and an hour after it
        r = _go(folder, calls, datetime.fromtimestamp(IN_WINDOW + late, timezone.utc), resume=late > 0)
        assert r["ran"] == 0 and calls == [] and not list((folder / "claude").glob("*/result.json"))
    events = [json.loads(x)["event"] for x in (folder / "claude/attempts.jsonl").read_text(encoding="utf-8").splitlines()]
    assert events == ["market_closed"] * 6
    assert _go(folder, calls, datetime.fromtimestamp(IN_WINDOW - 1, timezone.utc), resume=True)["ran"] == 3


def test_no_forecast_starts_from_an_old_snapshot(tmp_path, monkeypatch):
    folder, _, snap = _frozen(tmp_path)
    monkeypatch.setattr(T.S, "load", lambda p: snap)
    calls = []
    assert _go(folder, calls, datetime.fromtimestamp(AS_OF + 12 * 3600 + 1, timezone.utc))["ran"] == 0 and calls == []
    assert _go(folder, calls, datetime.fromtimestamp(AS_OF + 12 * 3600, timezone.utc), resume=True)["ran"] == 3
