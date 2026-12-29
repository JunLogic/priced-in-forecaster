"""scripts/method/score_pilot.py on a synthetic pilot day: a throwaway "launch74" with its own seal registry, no network."""

import importlib.util
import json
from pathlib import Path

import pytest
from m4_helpers import AS_OF, DUE, loose_targets, rec, tgt  # noqa: F401  (loose_targets is an autouse fixture)

from implied.method import seal, split

ROOT = Path(__file__).resolve().parents[2]
SHA, LATER = "a" * 40, "2026-12-19T00:00:00Z"
PULL = "2026-12-11T17:43:58Z"        # the pull, one hour before the records' as_of (56-N3: the rule must use the plan's time)
ON_TIME, LATE = "2026-12-11T19:43:58Z", "2026-12-12T04:13:58Z"   # 2 h and 10 h 30 min after the pull (LATE is 9 h 30 min after AS_OF)


def cluster(stream):
    return next(f"cluster:E{i}" for i in range(99) if split.split_of(f"cluster:E{i}") == stream)


@pytest.fixture
def day(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("score_pilot", ROOT / "scripts/method/score_pilot.py")
    sp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sp)
    monkeypatch.setattr(sp, "git", lambda *a: SHA if a[0] == "rev-parse" else "")
    for name in ("REPO_ROOT", "CONFIG_PATH", "SEALED_ROOT"):     # the script points these at the pilot; put them back after the test
        monkeypatch.setattr(seal, name, getattr(seal, name))
    seal._REG.clear()
    top = tmp_path / "launch74"
    cfg = json.loads((ROOT / "src/implied/method/config/seal.json").read_text(encoding="utf-8"))
    cfg.update(pinned_candidates={}, drop_files={}, looks_head_pin=None)
    packet = top / cfg["candidate_dir"] / "live" / "pilot_pull_1_X.json"
    packet.parent.mkdir(parents=True)
    packet.write_text(json.dumps({"split_version": split.SPLIT_VERSION, "candidates": [
        {"task_id": f"forecast:kalshi:{t}:X", "ticker": t, "event_ticker": f"EV{t}", "cluster_id": cluster(s), "split": s}
        for t, s in (("OPEN", "explore"), ("SHUT", "confirm"))]}), encoding="utf-8")
    c = top / "src/implied/method/config/seal.json"
    c.parent.mkdir(parents=True)
    c.write_text(json.dumps(cfg), encoding="utf-8")
    live = top / "runs/method/live-pilot"
    bank = live / "banks" / "X"
    (bank / "targets").mkdir(parents=True)
    (bank / "targets/targets.jsonl").write_text(json.dumps(tgt("forecast:kalshi:OPEN:X", 0.4, "EVOPEN", "forecast")) + "\n", encoding="utf-8")
    for arm, q in (("b", 0.5), ("g0", 0.3)):
        d = live / f"pilot-X-{arm}"
        d.mkdir()
        r = rec("forecast:kalshi:OPEN:X", q, "forecast", runner=f"runner-{arm}")
        r = r.model_copy(update={"log": r.log.model_copy(update={"finished_at": ON_TIME})})
        (d / "records.jsonl").write_text(r.model_dump_json() + "\n", encoding="utf-8")
        (d / "leaks-1.json").write_text(json.dumps({"records": []}), encoding="utf-8")
        (d / "batch.json").write_text(json.dumps({"config": {"runner_id": f"runner-{arm}"}}), encoding="utf-8")
        (d / "forecast_kalshi_OPEN_X").mkdir()
        (d / "forecast_kalshi_OPEN_X/status.json").write_text(json.dumps({"task_id": "forecast:kalshi:OPEN:X", "mode": "forecast", "state": "done",
                                                                          "outcome": "ok"}), encoding="utf-8")
    plan = tmp_path / "day.json"
    plan.write_text(json.dumps({"checkout": str(top), "bank": str(bank), "batch": "pilot-X", "midweek": False, "as_of_utc": PULL}), encoding="utf-8-sig")
    res = tmp_path / "res.jsonl"
    res.write_text(json.dumps({"task_id": "forecast:kalshi:OPEN:X", "kind": "price_t_plus_7", "value": 0.45, "resolved_at": DUE}) + "\n")

    def go(*extra, now=LATER, scorer=SHA):
        return sp.main(["--scorer", scorer, "--plan", str(plan), "--checkout", str(top), "--out", str(tmp_path / "scores"),
                        "--resolutions", str(res), "--now", now, *extra])
    go.top, go.live, go.plan, go.sp, go.out = top, live, plan, sp, tmp_path / "scores" / "pilot-X"
    yield go
    seal._REG.clear()


def test_both_arms_are_scored_and_the_pilot_is_not_written(day):
    before = {p: p.read_bytes() for p in day.top.rglob("*") if p.is_file()}
    day()
    rep = json.loads((day.out / "forecast.json").read_text(encoding="utf-8"))
    assert set(rep["arms"]) == {"runner-b/sonnet", "runner-g0/sonnet"} and "l1_recheck" in rep
    meta = json.loads((day.out / "scorer.json").read_text(encoding="utf-8"))
    assert meta["scorer"] == SHA and len(meta["inputs_sha256"]) >= 5 and (day.out / "forecast.md").is_file()
    assert {p: p.read_bytes() for p in day.top.rglob("*") if p.is_file()} == before
    with pytest.raises(SystemExit, match="never overwritten"):
        day()


def test_check_writes_nothing(day):
    assert day("--check") == 0 and not day.out.exists()


def test_a_confirm_record_is_refused_by_the_pilots_own_registry(day):
    f = day.live / "pilot-X-b" / "records.jsonl"
    f.write_text(f.read_text(encoding="utf-8") + rec("forecast:kalshi:SHUT:X", 0.5, "forecast").model_dump_json() + "\n", encoding="utf-8")
    with pytest.raises(seal.SealedContentError):
        day()
    assert not day.out.exists()


def test_a_confirm_target_is_refused_too(day):
    f = day.live / "banks/X/targets/targets.jsonl"
    f.write_text(f.read_text(encoding="utf-8") + json.dumps(tgt("forecast:kalshi:SHUT:X", 0.4, "EVSHUT", "forecast")) + "\n", encoding="utf-8")
    with pytest.raises(seal.SealedContentError):
        day()


def edit_plan(day, **kw):
    day.plan.write_text(json.dumps({**json.loads(day.plan.read_text(encoding="utf-8-sig")), **kw}), encoding="utf-8")


@pytest.mark.parametrize("change, kw, said", [
    (None, {"now": AS_OF}, "day 7 is only complete at 2026-12-18 18:53"),
    (None, {"scorer": "b" * 40}, "not at the pinned scorer"),
    (lambda d: d.sp.__dict__.update(git=lambda *a: SHA if a[0] == "rev-parse" else " M x"), {}, "changed files"),
    (lambda d: (d.live / "pilot-X-g0/records.jsonl").write_text(""), {}, "pilot-X-g0 has no records"),
    (lambda d: (d.live / "pilot-X-b/leaks-1.json").rename(d.live / "moved.json"), {}, "no leak scan"),
    (lambda d: edit_plan(d, bank=str(d.top / "runs/method/sealed/banks/X")), {}, "outside runs/method/live-pilot"),
    (lambda d: edit_plan(d, checkout="E:/elsewhere"), {}, "the plan is of"),
    (lambda d: (d.top / "src/implied/method/config/seal.json").rename(d.top / "s.json"), {}, "is missing"),
    (lambda d: edit_plan(d, as_of_utc=None), {}, "no as_of_utc"),
    (lambda d: edit_plan(d, as_of_utc="yesterday"), {}, "not a UTC time"),
    (lambda d: (d.live / "pilot-X-g0/records.jsonl").write_text('{"record_id": "broken"}\n', encoding="utf-8"), {}, "no valid record")])
def test_refusals(day, change, kw, said):
    if change:
        change(day)
    with pytest.raises(SystemExit, match=said):
        day(**kw)
    assert not day.out.exists()


def test_late_rule_d96_is_applied_from_the_plans_pull_time(day):
    f = day.live / "pilot-X-g0" / "records.jsonl"
    r = rec("forecast:kalshi:OPEN:X", 0.3, "forecast", runner="runner-g0")
    f.write_text(r.model_copy(update={"log": r.log.model_copy(update={"finished_at": LATE})}).model_dump_json() + "\n", encoding="utf-8")
    day()
    rep = json.loads((day.out / "forecast.json").read_text(encoding="utf-8"))
    assert rep["late_rule"]["late_hours"] == 10 and rep["late_rule"]["pull_time_utc"] == PULL
    g0, b = rep["arms"]["runner-g0/sonnet"]["L2"], rep["arms"]["runner-b/sonnet"]["L2"]
    assert g0["primary"]["n_records"] == 0 and g0["coverage"]["late"]["n_late"] == 1 and b["primary"]["n_records"] == 1
    assert rep["rule3"]["incomplete"] is True and rep["rule3"]["by_arm"]["runner-g0/sonnet"]["share"] == 1.0
    meta = json.loads((day.out / "scorer.json").read_text(encoding="utf-8"))
    assert meta["late_rule"] == "late = finished more than 10 h after the pull (D-96.2)" and meta["rule3_explore_incomplete"] is True


def more_targets(folder, n):
    f = folder / "targets/targets.jsonl"
    names = [t for t in (f"E{i}" for i in range(400)) if split.split_of(f"cluster:{t}") == "explore"][:n]
    f.write_text(f.read_text(encoding="utf-8") + "".join(json.dumps({**tgt(f"forecast:kalshi:{t}:X", 0.4, f"EV{t}", "forecast"),
                                                                     "cluster_id": f"cluster:{t}"}) + "\n" for t in names), encoding="utf-8")


def test_the_plans_bank_says_what_was_asked_not_the_folders(day):
    """56-S5 (D-97.3): the arms stopped after 1 of 5 tasks. Their folders show 1 task; the bank of the plan has 5."""
    more_targets(day.live / "banks/X", 4)
    day()
    r3 = json.loads((day.out / "forecast.json").read_text(encoding="utf-8"))["rule3"]
    for arm in ("runner-b/sonnet", "runner-g0/sonnet"):
        assert (r3["by_arm"][arm]["n_missing"], r3["by_arm"][arm]["n_never_started"], r3["by_arm"][arm]["tasks_asked"]) == (4, 4, 5)
    assert json.loads((day.out / "scorer.json").read_text(encoding="utf-8"))["rule3_explore_incomplete"] is True


def test_a_complete_day_stays_complete(day):
    day()
    r3 = json.loads((day.out / "forecast.json").read_text(encoding="utf-8"))["rule3"]
    assert r3["incomplete"] is False and {a: v["tasks_asked"] for a, v in r3["by_arm"].items()} == {"runner-b/sonnet": 1, "runner-g0/sonnet": 1}


def test_a_midweek_arm_is_counted_against_its_own_bank(day):
    import shutil
    top = day.live / "banks" / "M"
    for arm in ("b", "g0"):
        shutil.copytree(day.live / "banks/X", top / arm)
    more_targets(top / "g0", 1)                                       # only G0's update bank has a second task
    edit_plan(day, bank=str(top), midweek=True)
    day()
    by = json.loads((day.out / "forecast.json").read_text(encoding="utf-8"))["rule3"]["by_arm"]
    assert (by["runner-b/sonnet"]["tasks_asked"], by["runner-g0/sonnet"]["tasks_asked"], by["runner-g0/sonnet"]["n_never_started"]) == (1, 2, 1)
