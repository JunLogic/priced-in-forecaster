"""M8 harness: test-split guard, near-duplicate masking, clustered bootstrap, end-to-end on fixtures."""

import json

import numpy as np
import pytest

from implied.app.data import MarketData
from implied.app.evaluate import (TestSplitGuard, build_tasks, cluster_bootstrap, evaluate_cli, guard_test_split,
                                  near_duplicates)
from implied.app.pipeline import Pipeline
from implied.data.models import Market, PricePoint, to_ts

from .helpers import fixture_store, golden, make_store

DAY = 86400


def test_test_split_refused_without_flag(tmp_path, monkeypatch):
    monkeypatch.delenv("IMPLIED_ALLOW_TEST", raising=False)
    log = tmp_path / "eval" / "TEST_LOG.md"
    with pytest.raises(TestSplitGuard):
        guard_test_split("test", log, "abc", "qwen3:4b", "pre-registered V3 run")
    assert not log.exists()
    guard_test_split("dev", log, "abc", "qwen3:4b", "")  # dev is never guarded
    assert not log.exists()


def test_test_split_logs_before_running(tmp_path, monkeypatch):
    monkeypatch.setenv("IMPLIED_ALLOW_TEST", "1")
    log = tmp_path / "eval" / "TEST_LOG.md"
    with pytest.raises(TestSplitGuard):
        guard_test_split("test", log, "abc", "qwen3:4b", "")  # a reason is required
    guard_test_split("test", log, "abc123", "qwen3:4b", "V3 frozen app-v1.0-rc")
    guard_test_split("test", log, "abc123", "none", "V3 no-LLM arm")
    text = log.read_text(encoding="utf-8")
    assert text.count("| abc123 |") == 2 and "V3 frozen app-v1.0-rc" in text and "| none |" in text


def test_cli_refuses_test_split(tmp_path, monkeypatch, capsys):
    from implied.cli import main

    monkeypatch.delenv("IMPLIED_ALLOW_TEST", raising=False)
    db = fixture_store(tmp_path / "pm.db")
    with pytest.raises(SystemExit) as e:
        main(["evaluate", "--split", "test", "--db", str(db), "--out", str(tmp_path / "eval" / "results")])
    assert "refused" in str(e.value)
    assert not (tmp_path / "eval" / "TEST_LOG.md").exists()


def test_cluster_bootstrap():
    r = cluster_bootstrap(np.full(30, 0.1), [i // 3 for i in range(30)], n_boot=500)
    assert r["mean"] == pytest.approx(0.1) and r["lo"] == pytest.approx(0.1) and r["hi"] == pytest.approx(0.1)
    assert r["clusters"] == 10
    rng = np.random.default_rng(0)
    d = rng.normal(0, 1, 200)
    c_ind = cluster_bootstrap(d, list(range(200)), n_boot=1000)
    c_big = cluster_bootstrap(np.repeat(d[:20], 10), [i // 10 for i in range(200)], n_boot=1000)
    assert (c_big["hi"] - c_big["lo"]) > (c_ind["hi"] - c_ind["lo"])  # clustering widens the CI
    assert cluster_bootstrap(np.array([]), [])["mean"] is None


def test_near_duplicates_hide_copies_not_siblings(tmp_path):
    t = to_ts("2026-10-01")
    mk = lambda i, title, ev: Market(i, "polymarket", title, series=ev, open_time=t - 30 * DAY, close_time=t + 90 * DAY)
    ms = [mk("a", "Russia x Ukraine ceasefire by December 31, 2026?", "e1"),
          mk("b", "Russia x Ukraine ceasefire by March 31, 2027?", "e1"),             # sibling rung: evidence
          mk("c", "Russia x Ukraine ceasefire agreement by December 31, 2026?", "e2"),  # cross-event copy
          mk("d", "Russia x Ukraine ceasefire by December 31, 2026?", "e1"),           # same event, same rung
          mk("e", "Will Bitcoin hit $150k by December 31, 2026?", "e3")]
    ps = [PricePoint(m.id, t - DAY, 0.3) for m in ms]
    d = MarketData(make_store(tmp_path / "s.db", ms, ps))
    assert near_duplicates(d.view(t), "a") == {"c", "d"}


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    return MarketData(fixture_store(tmp_path_factory.mktemp("fx") / "fx.db"))


def test_tasks_are_seeded_and_leak_free(fx):
    w = ("2026-10-12", "2026-10-15")
    a = build_tasks(fx, "dev", 15, seed=1, window=w)
    b = build_tasks(fx, "dev", 15, seed=1, window=w)
    assert [x.task_id for x in a] == [x.task_id for x in b] and len(a) == 15
    for t in a:
        assert t.market_id in t.hidden and 0.03 <= t.truth <= 0.97
        v = fx.view(t.as_of, hidden=frozenset(t.hidden))
        assert t.market_id not in v.open_ids()
        assert t.stratum in ("ladder", "siblings", "isolated", "hidden-event")


def test_end_to_end_dev_eval_on_fixtures(fx, tmp_path):
    out = tmp_path / "eval" / "results"
    res = evaluate_cli(fx, "dev", 12, 0, Pipeline(fx), "none", out, window=("2026-10-12", "2026-10-15"),
                       log=lambda s: None)
    s = res["summary"]
    assert set(s["systems"]) == {"app", "heuristic", "nearest"}
    app = s["systems"]["app"]
    assert 0.0 <= app["coverage"] <= 1.0 and "nearest" in app["vs"] and "heuristic" in app["vs"]
    for r in res["tasks"]:
        assert not set(r["systems"]["app"].get("used", [])) & set(r["hidden"])  # hidden never used
    f = out / "dev-app-v1.0-none.json"
    assert f.exists() and (out / "dev-app-v1.0-none.md").exists()
    assert json.loads(f.read_text(encoding="utf-8"))["meta"]["split"] == "dev"


def test_exhaustive_cli_runs_all_eligible_fixture_market_days(tmp_path, monkeypatch):
    from implied.cli import main

    t = to_ts("2026-11-01")
    new = [Market(f"rung{i}", "polymarket", f"Will the treaty pass by November {i}, 2026?",
                  series="new", open_time=t, close_time=t + 60 * DAY) for i in (15, 20, 25)]
    old = [
        Market("old", "polymarket", "Will Alice Wu win the North District election?",
               series="spanning", open_time=t - 30 * DAY, close_time=t - DAY),
        Market("spanning", "polymarket", "Will Bob Lane win the North District election?",
               series="spanning", open_time=t, close_time=t + 30 * DAY),
    ]
    sports = Market("sport", "polymarket", "Will Alice win the tennis final?",
                    series="sports", open_time=t, category="tennis")
    db = make_store(tmp_path / "pm.db", new + old + [sports],
                    [PricePoint(m.id, t + day * DAY, p)
                     for m, p in zip(new + [old[1], sports], (.2, .4, .6, .45, .55)) for day in range(3)]
                    + [PricePoint("old", t - 30 * DAY, .38)])
    log_dir = tmp_path / "eval"
    monkeypatch.setenv("IMPLIED_ALLOW_TEST", "1")
    main(["evaluate", "--split", "test", "--n", "all", "--seed", "0", "--no-llm",
          "--db", str(db), "--out", str(log_dir / "results"), "--start", "2026-11-01", "--end", "2026-11-03",
          "--reason", "synthetic fixture smoke test"])
    paths = list((log_dir / "results").glob("test-*.json"))
    assert len(paths) == 1
    result = json.loads(paths[0].read_text(encoding="utf-8"))
    assert result["meta"]["task_selection"] == "all eligible market-days"
    assert result["meta"]["n"] == result["summary"]["n"] == len(result["tasks"]) == 9
    assert {(r["market_id"], r["as_of"]) for r in result["tasks"]} == {
        (m.id, t + day * DAY) for m in new for day in range(3)}
    assert all(row["market_id"] in row["hidden"] for row in result["tasks"])
    app = result["summary"]["systems"]["app"]
    assert app["coverage_ci"]["clusters"] == 1
    assert app["range_calibration"]["n"] > 0 and app["range_calibration"]["clusters"] == 1
    assert len([r for r in (log_dir / "TEST_LOG.md").read_text(encoding="utf-8").splitlines() if "synthetic fixture smoke test" in r]) == 1
