"""The two comparisons (harness/compare.py; its constants are those of the second one): the budget, going on after a stop, the balance of the arms, the frozen questions, the leak rule. No model is asked."""
import gzip
import hashlib
import json
import os
import time
from pathlib import Path

import pytest

from implied.method.harness import bench as B, compare as C
from test_harness import AS_OF, _ladder_snapshot, _row

EVAL = Path(__file__).resolve().parents[2] / "eval/method_v1"


@pytest.fixture
def bank(tmp_path, monkeypatch):
    """Six questions of three topics in a small snapshot, and the stand-in for claude."""
    lad = _ladder_snapshot()
    rows, events, tasks = list(lad.rows), dict(lad.events), []
    for i in range(6):
        ev, t = f"KXQ{i}-27", f"KXQ{i}-27-A"
        rows.append({**_row(t, ev, None, 0.2 + i / 10, title=f"Will minister Quixley{i} resign before February?", series=f"KXQ{i}"), "strike_type": "custom", "yes_sub_title": ""})
        events[ev] = {"event_ticker": ev, "title": rows[-1]["title"], "markets": []}
        tasks.append({"ticker": t, "event_ticker": ev, "series_ticker": f"KXQ{i}", "cluster": f"KXQ{i}", "topic": "abc"[i // 2]})
    snap, frozen = tmp_path / "snap", tmp_path / "frozen"
    snap.mkdir(), frozen.mkdir()
    (snap / "rows.json.gz").write_bytes(gzip.compress(json.dumps(rows).encode()))
    (snap / "events.json.gz").write_bytes(gzip.compress(json.dumps(events).encode()))
    (snap / "snapshot.json").write_text(json.dumps({"as_of": AS_OF, "snapshot_id": "small"}))
    (frozen / "tasks.json").write_text(json.dumps({"as_of": "x", "n": 6, "tasks": tasks}))
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    (frozen / "frozen.json").write_text(json.dumps({"tasks_sha256": sha(frozen / "tasks.json"), "snapshot_id": "small", "snapshot_path": str(snap), "prices_sha256": sha(snap / "rows.json.gz"), "src_tree": "-"}))
    (frozen / "clusters.json").write_text("{}")
    monkeypatch.setattr(C, "FROZEN", frozen)
    monkeypatch.setattr(B, "BENCH_ROOT", tmp_path / "real")
    from implied.method.harness import cli, pack
    monkeypatch.setattr(pack, "NEWS_INDEX", pack.NO_NEWS)
    monkeypatch.setattr(cli, "judge_backend", cli.judge_backend)  # ``rehearse`` replaces it
    root = tmp_path / "bench"
    root.mkdir()
    return root


def go(root, what="run", *more):
    return C.main([what, "--rehearse", str(root), *more])


def runs(root):
    return json.loads((root / C.BANK / "runs.json").read_text(encoding="utf-8"))


def asked(root):
    return len(list((root / "fake_calls").iterdir()))


def test_the_whole_path_with_a_limit_on_the_way_and_nothing_paid_twice(bank, monkeypatch):
    monkeypatch.setattr(C.run, "__defaults__", (1, *C.run.__defaults__[1:]))
    (bank / "fake.json").write_text('{"limit": [6]}')
    assert go(bank) == 3 and asked(bank) == runs(bank)["total"] == 6  # it stops at the first refusal
    with pytest.raises(SystemExit, match="questions are open"):
        go(bank, "score")
    assert not (bank / C.BANK / "closed.json").exists() and not (bank / C.BANK / "score.json").exists()
    assert go(bank) == 0
    d = bank / C.BANK
    assert all((d / a / f"KXQ{i}-27-A" / "result.json").exists() for a in ("SpM", "V4pM") for i in range(6))
    kinds = [x["kind"] for x in runs(bank)["log"]]
    n = kinds.count("plan")
    assert asked(bank) == len(kinds) and n == 6 and kinds.count("choose") <= 6 and kinds.count("step_e") == 6
    assert len(kinds) - 1 == sum(1 for f in d.glob("V4pM/*/steps/*/reply.json")) + 6  # one call for each answer that was kept, and the refused one
    before = asked(bank)
    assert go(bank) == 0 and asked(bank) == before  # nothing is left to ask
    assert go(bank, "score") == 0
    s = json.loads((d / "score.json").read_text(encoding="utf-8"))
    assert s["answers"]["old"]["runs"] == s["answers"]["new"]["runs"] == 6 and s["result"].startswith("too few pairs")
    with pytest.raises(SystemExit, match="was scored"):
        go(bank)


def test_the_run_stops_itself_before_the_call_after_the_last(bank, monkeypatch):
    monkeypatch.setattr(C, "MAX_CALLS", 13)
    monkeypatch.setattr(C, "ROOM", 1)  # so that only the counter itself can stop it, in the middle of a question
    (bank / "fake.json").write_text('{"bad_item": true}')  # every judge step asks for a repair too
    assert go(bank) == 0
    assert asked(bank) == runs(bank)["total"] == 13 and "repair" in [x["kind"] for x in runs(bank)["log"]]
    assert go(bank) == 0 and asked(bank) == 13
    assert json.loads((bank / C.BANK / "last_stop.json").read_text())["stopped"] == "budget"
    go(bank, "score")  # allowed: no call is left


def test_no_question_starts_that_the_budget_cannot_finish(bank, monkeypatch):
    monkeypatch.setattr(C, "MAX_CALLS", 40)
    assert go(bank) == 0
    d, n = bank / C.BANK, runs(bank)["total"]
    pairs = [i for i in range(6) if all((d / a / f"KXQ{i}-27-A" / "result.json").exists() for a in ("SpM", "V4pM"))]
    begun = {p.name for a in ("SpM", "V4pM") for p in (d / a).glob("KX*")}
    assert 40 - C.ROOM < n <= 40 and len(pairs) == len(begun) >= 3


def test_calls_that_cannot_be_counted_stop_everything(bank):
    (bank / C.BANK / "SpM").mkdir(parents=True)
    with pytest.raises(SystemExit, match="cannot be counted"):
        go(bank)
    (bank / C.BANK / "runs.json").write_text('{"total": ')
    with pytest.raises(SystemExit, match="cannot be"):
        go(bank)


def test_a_technical_fault_gets_one_second_try_and_three_in_a_row_stop_the_run(bank, monkeypatch):
    monkeypatch.setattr(C.run, "__defaults__", (1, *C.run.__defaults__[1:]))
    C.rehearse(bank), C.install(False)
    count, fail = {}, {("KXQ0-27-A", C.OLD): 1, ("KXQ2-27-A", C.NEW): 9}

    def ask(bank_, arm, n, resume, only, say=None, max_total=None, lane=""):
        k = only[0], arm
        count[k] = count.get(k, 0) + 1
        f = C.folder(arm, only[0]) / "result.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        bad = count[k] <= fail.get(k, 0)
        f.write_text(json.dumps({"failed": ["model_error"], "meta": {}} if bad else {"q": 0.5, "valid": False, "failed": ["parts"], "meta": {}}))
    out = C.run(ask=ask, say=lambda t: None)
    assert out["stopped"] == "all done" and count[("KXQ0-27-A", C.OLD)] == 2 and count[("KXQ2-27-A", C.NEW)] == 2
    assert sum(count.values()) == 14  # an answer that fails its own checks is not asked again
    fail.update({(f"KXQ{i}-27-A", a): 9 for i in range(6) for a in (C.OLD, C.NEW)})
    count.clear()
    for f in (B.BENCH_ROOT / C.BANK).glob("*/*/result*.json"):
        f.unlink()
    assert C.run(ask=ask, say=lambda t: None)["stopped"].startswith("three technical faults") and sum(count.values()) == 3


@pytest.mark.parametrize("folder", ["compare", "compare_repeat"])
def test_the_arms_alternate_and_a_cut_leaves_mixed_pairs(folder):
    tasks = json.loads((EVAL / folder / "tasks.json").read_text(encoding="utf-8"))["tasks"]
    topic, plan = {t["ticker"]: t["topic"] for t in tasks}, C.plan_of(tasks)
    assert len(plan) == len(tasks) == len({x for x, _ in plan})
    for cut in range(6, len(plan) + 1, 6):
        first = [(topic[x], arms[0]) for x, arms in plan[:cut]]
        assert all(first.count((g, a)) == cut // 6 for g in set(topic.values()) for a in (C.OLD, C.NEW))


def test_nothing_is_asked_while_the_live_experiment_needs_the_pc(bank, monkeypatch):
    """The run stops between two questions, and goes on later without paying twice."""
    told = iter([None, "the live run started"])
    monkeypatch.setattr(C, "LANES", 1)
    C.rehearse(bank)
    C.install(check_code=False)
    out = C.run(lanes=1, say=lambda m: None, held=lambda: next(told))
    assert out["stopped"] == "the live run started" and out["pairs"] == 1
    before = len(asked_files(bank))
    assert C.run(lanes=1, say=lambda m: None, held=lambda: "still running")["pairs"] == 1 and len(asked_files(bank)) == before


def asked_files(root):
    return list((root / "fake_calls").iterdir())


@pytest.mark.skipif(not (C.QUEUE / "app/gpuq_pilot.py").is_file(), reason="the GPU queue exists only on the author's PC")
def test_the_gate_reads_the_queues_own_rule(tmp_path):
    from datetime import datetime

    class Pc:
        def __init__(self, log, state="ready"):
            self.log, self.state = log, state

        def tasks(self):
            import gpuq_pilot as G
            return {n: G.Task(state=self.state) if "state" in G.Task.__dataclass_fields__ else None for n in (*G.PILOT_TASKS, *G.OTHER_TASKS)}

        def day_log_text(self):
            return self.log
    (tmp_path / "app").mkdir()
    C.live_run()  # puts the queue's folder on the path
    line = "[2026-12-24 {}] run_hidden: pilot_day.ps1 {}\n"
    begun, ended = line.format("14:00:05", "started (process 1"), line.format("19:10:00", "ended with exit code 0 after 5 h")
    at = lambda h, m=0, d=24: datetime(2026, 12, d, h, m)  # noqa: E731
    gate = lambda log, now, **k: C.live_run(tmp_path, now, Pc(log, **k))  # noqa: E731
    assert "not run yet" in gate("", at(20))
    assert "no end line" in gate(begun, at(20))
    assert gate(begun + ended, at(20)) is None
    assert "is running" in gate(begun + ended, at(20), state="running")
    assert "cannot be read" in gate(begun + ended, at(20), state="?")
    assert "27 Dec" in gate(begun + ended, at(11, d=27))


def test_what_is_kept_and_what_is_put_aside(tmp_path):
    assert C.trouble({"q": 0.4, "failed": ["source_dates"], "meta": {"calls": [{"step": "judge", "status": "ok"}]}}) is None
    assert C.trouble({"failed": ["model_limit"]}) == "limit" and C.trouble({"q": 0.4, "failed": [], "meta": {"votes_stopped": "limit"}}) == "limit"
    assert C.trouble({"failed": ["model_timeout"]}) == C.trouble({"failed": ["exception"]}) == C.trouble({"q": 0.4, "failed": [], "meta": {"votes_stopped": "error"}}) == "fault"
    assert C.trouble({"q": 0.4, "failed": ["judgement_schema"], "meta": {"calls": [{"step": "E", "status": "ok"}, {"step": "E-repair", "status": "limit"}]}}) == "limit"  # v0.3 gives the broad rate then
    assert C.trouble({"q": 0.4, "failed": [], "meta": {"calls": [{"step": "because", "status": "limit"}]}}) is None  # the number was final before


def test_an_old_reply_is_not_taken_for_the_answer_to_a_newer_prompt(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "BENCH_ROOT", tmp_path)
    for step, reply, prompt in (("judge", 100, 200), ("plan", 200, 100)):
        d = C.folder(C.NEW, "T") / "steps" / step
        d.mkdir(parents=True)
        for n, at in (("reply.json", reply), ("prompt.txt", prompt)):
            (d / n).write_text("{}")
            os.utime(d / n, (at, at))
    C.tidy([{"ticker": "T"}])
    assert not (C.folder(C.NEW, "T") / "steps/judge/reply.json").exists() and (C.folder(C.NEW, "T") / "steps/plan/reply.json").exists()


def test_a_usage_reading_counts_only_while_its_window_runs():
    res = lambda used, resets, **k: {"meta": {"calls": [{"rate_limit": {"unifiedWindows": {"five_hour": {"utilization": used, "resetsAt": resets}}}, **k}]}}  # noqa: E731
    seen = C.usage(res(0.93, 1000), {}, 10)
    assert "93%" in C.too_full(seen, 999) and C.too_full(seen, 1001) is None
    assert C.usage(res(0.50, 1000), dict(seen), 20)["five_hour"]["used"] == 0.93 and C.usage(res(0.10, 2000), dict(seen), 20)["five_hour"]["used"] == 0.10
    assert C.usage(res(0.03, 1000), dict(seen), 11 + C.STALE)["five_hour"] == {"used": 0.03, "resets": 1000.0, "at": 11 + C.STALE}  # a reset by hand keeps the window's end
    assert C.usage(res(0.99, 9000, reused=True), {}) == {}
    assert C.too_full({"seven_day": {"used": 0.74, "resets": 9e9}}, time.time()) is None and "75%" in C.too_full({"seven_day": {"used": 0.75, "resets": 9e9}}, time.time())


def _full_week(root, age, **more):
    C.rehearse(root), C.install(False)
    (root / C.BANK / "runs.json").write_text('{"total": 0, "by_arm": {}}')
    (root / C.BANK / "usage.json").write_text(json.dumps({"seven_day": {"used": 0.95, "resets": time.time() + 9e5, "at": time.time() - age, **more}}))


def _answers(root, used, count):
    def ask(bank_, arm, n, resume, only, say=None, max_total=None, lane=""):
        count.append((only[0], arm))
        time.sleep(0.05)
        f = C.folder(arm, only[0]) / "result.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        call = {"step": "judge", "status": "ok", "rate_limit": {"unifiedWindows": {"seven_day": {"utilization": used, "resetsAt": time.time() + 9e5}}}}
        f.write_text(json.dumps({"q": 0.5, "valid": True, "failed": [], "meta": {"calls": [call]}}))
    return ask


def test_an_old_full_reading_lets_one_question_through_and_the_run_goes_on_after_a_reset(bank, monkeypatch):
    """The first run kept the old 95% after a reset by hand and could never go on."""
    monkeypatch.setattr(C, "WAIT", 0.01)
    count = []
    _full_week(bank, C.STALE - 60)
    assert "95%" in C.run(ask=_answers(bank, 0.10, count), say=lambda m: None)["stopped"] and not count  # the reading is still young
    _full_week(bank, C.STALE + 60)
    out = C.run(ask=_answers(bank, 0.10, count), say=lambda m: None)
    assert out["stopped"] == "all done" and len(count) == 12 and len({x for x, _ in count[:2]}) == 1  # nothing ran beside the first answer
    assert json.loads((bank / C.BANK / "usage.json").read_text())["seven_day"]["used"] == 0.10


def test_a_week_that_is_really_full_costs_one_question_and_not_one_every_half_hour(bank, monkeypatch):
    monkeypatch.setattr(C, "WAIT", 0.01)
    count, seen = [], lambda: json.loads((bank / C.BANK / "usage.json").read_text())["seven_day"]  # noqa: E731
    _full_week(bank, C.STALE + 60)
    out = C.run(ask=_answers(bank, 0.96, count), say=lambda m: None)
    assert "96%" in out["stopped"] and len(count) == 2 and len({x for x, _ in count}) == 1 and out["pairs"] == 1  # the question is finished
    tried = seen()["tried"]
    _full_week(bank, C.STALE + 60, tried=tried)
    assert "95%" in C.run(ask=_answers(bank, 0.96, count), say=lambda m: None)["stopped"] and len(count) == 2
    _full_week(bank, C.STALE + 60, tried=tried - C.AGAIN)
    C.run(ask=_answers(bank, 0.96, count), say=lambda m: None)
    assert len(count) == 4
    _full_week(bank, C.STALE + 60)
    assert C.run(ask=_answers(bank, 0.10, count), say=lambda m: None, held=lambda: "the live run started")["stopped"] == "the live run started" and len(count) == 4


def test_no_question_after_the_last_hour(monkeypatch):
    from datetime import datetime
    monkeypatch.setattr(C, "live_run", lambda now: None)
    assert C.hold(datetime(2026, 12, 27, 9, 59)) is None and "has passed" in C.hold(datetime(2026, 12, 27, 10, 0))
    assert C.FULL == {"five_hour": 0.90, "seven_day": 0.75}


def test_only_one_runner_at_a_time_and_its_leftovers_are_cleared(tmp_path):
    (tmp_path / "SpM").mkdir()
    (tmp_path / "SpM/runner-0.lock").write_text("4711")
    with C.only_one(tmp_path):
        assert not (tmp_path / "SpM/runner-0.lock").exists()
        with pytest.raises(SystemExit, match="already running"):
            with C.only_one(tmp_path):
                pass
    with C.only_one(tmp_path):
        pass


# ------------------------------------------------------------------ the score
def _rows(kls, kinds=None, **over):
    return {f"t{i}": {"q": 0.5, "valid": True, "kl": k, "brier": k / 3, "leak_kinds": (kinds or {}).get(i, []), "leak": bool((kinds or {}).get(i))} | over.get(f"t{i}", {}) for i, k in enumerate(kls)}


def test_real_odds_in_one_arm_leave_a_question_out_of_both_and_a_near_number_does_not():
    old, new = _rows([0.1] * 30, {0: ["odds_pattern"], 1: ["near_target"]}), _rows([0.2] * 30, {2: ["near_target", "odds_pattern"], 3: ["near_target"]}, t4={"q": None, "kl": None})
    main, strict = C.compare(new, old, {}, "odds"), C.compare(new, old, {}, "any")
    assert main["n"] == 27 and strict["n"] == 25 and abs(main["kl"] - 0.1) < 1e-9 and main["a_nearer"] == 0
    assert C.reading(main) == "the new version is WORSE" and C.reading(C.compare(old, new, {}, "odds")) == "the new version is BETTER"
    assert C.reading(C.compare(_rows([0.1] * 19), _rows([0.2] * 19), {}, "odds")).startswith("too few pairs (19)")


def test_the_interval_draws_whole_clusters_and_is_the_same_every_time():
    kls = [0.3 if i < 10 else 0.05 for i in range(30)]
    a, b = _rows(kls), _rows([0.1] * 30)
    one, again, tied = C.compare(a, b, {}, "odds"), C.compare(a, b, {}, "odds"), C.compare(a, b, {f"t{i}": "same" for i in range(10)}, "odds")
    assert one == again and tied["clusters"] == 21 and one["kl"] == pytest.approx(tied["kl"], abs=1e-12)  # the order of the sum differs
    assert tied["kl_ci95"][1] - tied["kl_ci95"][0] > 1.5 * (one["kl_ci95"][1] - one["kl_ci95"][0])
    assert C.reading({"n": 30, "kl_ci95": [-0.02, 0.045]}) == "no clear difference; the new version is not worse by more than 0.045, and not better by more than 0.020"
    assert (C.BOOTS, C.MAX_CALLS) == (10_000, 420)


# ------------------------------------------------------------------ the frozen questions
def test_the_frozen_questions_are_new_and_one_of_a_kind():
    d = EVAL / "compare"
    raw, frozen = (d / "tasks.json").read_bytes(), json.loads((d / "frozen.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(raw).hexdigest() == frozen["tasks_sha256"]
    tasks = json.loads(raw)["tasks"]
    assert [sum(t["topic"] == g for t in tasks) for g in ("politics", "geopolitics", "economics")] == [14, 14, 14]
    assert len({t["series_ticker"] for t in tasks}) == len({t["event_ticker"] for t in tasks}) == 42 and min(t["days_to_deadline"] for t in tasks) >= 7
    used = [t for p in ("a5", "local_ab") for t in json.loads((EVAL / p / "tasks.json").read_text(encoding="utf-8"))["tasks"]]
    left = set(json.loads((d / "left_out.json").read_text(encoding="utf-8"))["series"])
    assert not {t["series_ticker"] for t in tasks} & ({t["series_ticker"] for t in used} | left) and not {t["event_ticker"] for t in tasks} & {t["event_ticker"] for t in used}
    assert set(json.loads((d / "clusters.json").read_text(encoding="utf-8"))) <= {t["ticker"] for t in tasks}
    assert not {k for t in tasks for k in t} & {"price", "bid", "ask", "last_price"}  # the hidden prices are not in the file


def test_the_second_questions_are_new_and_one_of_a_kind():
    d, first, load = EVAL / "compare_repeat", EVAL / "compare", lambda p: json.loads(p.read_text(encoding="utf-8"))  # noqa: E731
    raw, bank = (d / "tasks.json").read_bytes(), load(d / "tasks.json")
    assert hashlib.sha256(raw).hexdigest() == load(d / "frozen.json")["tasks_sha256"] and bank["seed"] == C.BANK
    tasks = bank["tasks"]
    n = len(tasks)
    assert C.MAX_CALLS == 10 * n and [sum(t["topic"] == g for t in tasks) for g in ("politics", "geopolitics", "economics")] == [n // 3] * 3
    assert len({t["series_ticker"] for t in tasks}) == len({t["event_ticker"] for t in tasks}) == n and min(t["days_to_deadline"] for t in tasks) >= 7
    used = [t for p in ("a5", "local_ab", "compare") for t in load(EVAL / p / "tasks.json")["tasks"]]
    left = set(load(d / "left_out.json")["series"])
    assert set(load(first / "left_out.json")["series"]) <= left
    assert not {t["series_ticker"] for t in tasks} & ({t["series_ticker"] for t in used} | left) and not {t["event_ticker"] for t in tasks} & {t["event_ticker"] for t in used}
    assert not {t["ticker"] for t in tasks} & left and not {k for t in tasks for k in t} & {"price", "bid", "ask", "last_price"}
    one, two, both = load(first / "clusters.json"), load(d / "clusters.json"), load(d / "clusters_both.json")
    assert set(two) <= {t["ticker"] for t in tasks} and {**one, **two}.items() <= both.items()
    assert set(both) <= {t["ticker"] for t in [*tasks, *load(first / "tasks.json")["tasks"]]}


# ------------------------------------------------------------------ both runs together
def test_both_runs_together(tmp_path, monkeypatch, capsys):
    import importlib.util
    spec = importlib.util.spec_from_file_location("compare_both", Path(__file__).resolve().parents[2] / "scripts/method/compare_both.py")
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    part = lambda name, new: {"rows": {k: {f"{name}{t}": r for t, r in rows.items()} for k, rows in (("old", _rows([0.1] * 30)), ("new", _rows(new)))}}  # noqa: E731
    one, two = part("a", [0.2] * 30), part("b", [0.2 + 0.001 * i for i in range(30)])
    for s in (one, two):
        s["main"] = C.compare(s["rows"]["new"], s["rows"]["old"], {}, "odds")
    out = M.both(one, two, {"at0": "same", "bt0": "same"})
    assert out["main"]["n"] == 60 and out["main"]["clusters"] == 59 and out["we say"] == "the result held up on new questions"
    ci = lambda lo, hi, n=30: {"n": n, "kl_ci95": [lo, hi]}  # noqa: E731
    assert M.say_so(ci(-0.1, 0.1), ci(0.01, 0.1)).startswith("not confirmed") and M.say_so(ci(-0.2, -0.1), ci(0.01, 0.1)).startswith("they contradict")
    assert M.say_so(ci(-0.1, 0.1), ci(-0.1, 0.1)).startswith("no clear difference") and M.say_so(ci(0.1, 0.2), ci(0.1, 0.2, 19)).startswith("one of the two")
    with pytest.raises(SystemExit, match="in both runs"):
        M.both(one, one, {})
