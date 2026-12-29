"""The training guard of D-54 and D-56: a planted excluded event must make every training build raise."""

import json
import sqlite3
import sys
from pathlib import Path

import pytest

from implied.data.kalshi_twins import DAY, Event, k3_match, pairs_above, situation_clusters, tfidf
from implied.data.kalshi_world import count_sealed, load_kalshi_events
from implied.data.models import to_ts
from implied.data.store import MarketStore
from implied.forecaster import HeuristicPolicy, TaskBuilder, World, build_context, exclusions
from implied.forecaster.exclusions import ExcludedEventError
from implied.forecaster.rl import build_rows, build_sft_rows, make_reward_fn, write_dataset
from implied.forecaster.synthetic import make_event_universe
from implied.forecaster.tasks import save_tasks

ROOT = Path(__file__).resolve().parents[1]


def plant(monkeypatch, tmp_path, polymarket=(), kalshi=(), world=None):
    """Point the guard at a list naming these events."""
    def entry(event):
        ids = [] if world is None else sorted(m.id for m in world.markets.values() if m.series == event)
        return {"reasons": ["cohort"], "market_ids": ids}

    path = tmp_path / "excluded.json"
    path.write_text(json.dumps({"kalshi_events": {e: entry(e) for e in kalshi},
                                "polymarket_events": {e: entry(e) for e in polymarket}}), encoding="utf-8")
    monkeypatch.setattr(exclusions, "EXCLUSION_FILE", path)
    return path


@pytest.fixture(scope="module")
def world():
    return World(make_event_universe(seed=1))


def draw(world, n=40, **kw):
    return TaskBuilder(world, seed=0).build(n, hide_event_frac=0.15, **kw)


def an_event_task(world, tasks):
    return next(t for t in tasks if world.markets[t.target_id].series)


# ----------------------------------------------------------------- the guard
def test_planted_event_raises_in_every_training_build(monkeypatch, tmp_path, world):
    plant(monkeypatch, tmp_path)
    tasks = draw(world)
    t = an_event_task(world, tasks)
    event = world.markets[t.target_id].series
    rows = build_rows(world, [t])
    plant(monkeypatch, tmp_path, polymarket=[event], world=world)

    with pytest.raises(ExcludedEventError, match="TaskBuilder.build"):
        draw(world)
    with pytest.raises(ExcludedEventError, match="build_rows"):
        build_rows(world, [t])
    with pytest.raises(ExcludedEventError, match="build_sft_rows"):
        build_sft_rows(world, [t], [HeuristicPolicy()])
    with pytest.raises(ExcludedEventError, match="reward"):
        make_reward_fn(world)(completions=["{}"], task=[t.to_json()])
    out = tmp_path / "rows.jsonl"
    with pytest.raises(ExcludedEventError, match="write_dataset"):
        write_dataset(rows, str(out))
    assert not out.exists()
    # evaluation may still look, but only by saying so
    assert build_rows(world, [t], allow_excluded=True)
    assert draw(world, allow_excluded=True)


def test_planted_event_raises_when_it_is_only_a_candidate(monkeypatch, tmp_path, world):
    plant(monkeypatch, tmp_path)
    for t in draw(world):
        target = world.markets[t.target_id].series
        shown = [world.markets[c.market_id].series for c in build_context(world, t, k=30).candidates]
        other = next((s for s in shown if s and s != target), None)
        if other:
            break
    assert other
    plant(monkeypatch, tmp_path, polymarket=[other], world=world)
    exclusions.check_tasks([t], "target only", world)  # the task itself is fine
    with pytest.raises(ExcludedEventError, match="build_rows"):
        build_rows(world, [t])
    with pytest.raises(ExcludedEventError, match="reward"):
        make_reward_fn(world)(completions=["{}"], task=[t.to_json()])


def test_leaving_listed_events_out_on_purpose_builds(monkeypatch, tmp_path, world):
    plant(monkeypatch, tmp_path)
    event = world.markets[an_event_task(world, draw(world)).target_id].series
    plant(monkeypatch, tmp_path, polymarket=[event], world=world)
    reduced = exclusions.training_world(world)
    assert all(m.series != event for m in reduced.markets.values())
    assert any(m.series == event for m in world.markets.values())  # the original is untouched
    tasks = draw(reduced, market_filter=exclusions.allowed_market)
    assert len(tasks) == 40
    assert build_rows(reduced, tasks)


def test_missing_or_unreadable_list_fails_closed(monkeypatch, tmp_path, world):
    monkeypatch.setattr(exclusions, "EXCLUSION_FILE", tmp_path / "absent.json")
    with pytest.raises(ExcludedEventError, match="cannot be read"):
        draw(world)
    for text in ("{", "{}", '{"kalshi_events": ["X"], "polymarket_events": {}}',
                 '{"kalshi_events": {"X": {}}, "polymarket_events": {}}'):
        bad = tmp_path / "bad.json"
        bad.write_text(text, encoding="utf-8")
        monkeypatch.setattr(exclusions, "EXCLUSION_FILE", bad)
        with pytest.raises(ExcludedEventError, match="cannot be read"):
            exclusions.check_events(["anything"], "test")


def test_kalshi_ids_and_finished_rows(monkeypatch, tmp_path):
    plant(monkeypatch, tmp_path, kalshi=["KXFED-26OCT", "KXBARE"], polymarket=["some-election"])
    x = exclusions.load_exclusions()
    assert x.has_id("kalshi:KXFED-26OCT-T4.25")  # a market of a listed event that the list did not name
    assert x.has_id("kalshi:KXFED-26OCT")
    assert x.has_id("kalshi:KXBARE")
    assert not x.has_id("kalshi:KXBARE-26OCT-T1")  # a one-part ticker does not swallow its series
    assert not x.has_id("kalshi:KXFED-26NOV-T4.25")
    assert not x.has_id("polymarket:KXFED-26OCT-T4.25")
    exclusions.check_rows([{"prompt": "price of kalshi:KXFED-26NOV-T4.", "event": "other"}], "ok")
    for row in ({"prompt": [{"content": "- kalshi:KXFED-26OCT-T4.25 | 0.4"}]},
                {"task_id": "masked:kalshi:KXFED-26OCT-T4:2026-09-02:h7"}, {"event": "some-election"},
                json.dumps({"x": "kalshi:KXFED-26OCT-B5."})):
        with pytest.raises(ExcludedEventError):
            exclusions.check_rows([row], "rows")


def no_model(monkeypatch):
    """The trainer module with its model loader replaced: if the guard ever lets a build through, the test fails
    here instead of fetching and training a real model."""
    from implied.forecaster import train

    def reached(*a, **k):
        raise AssertionError("the guard let a training build reach the model loader")

    monkeypatch.setattr(train, "_load", reached)
    return train


def test_train_entry_points_raise(monkeypatch, tmp_path, world):
    """The SFT trainer refuses before any model is loaded; the train-v1 task loader refuses too."""
    pytest.importorskip("trl")
    trainer = no_model(monkeypatch)
    plant(monkeypatch, tmp_path)
    tasks = draw(world, 60)
    t = an_event_task(world, tasks)
    event = world.markets[t.target_id].series
    sft = tmp_path / "sft.jsonl"
    write_dataset(build_sft_rows(world, tasks, [HeuristicPolicy()], balance=0), str(sft))
    rows = [json.loads(line) for line in sft.read_text(encoding="utf-8").splitlines()]
    named = next(r for r in rows if r["task_id"].startswith("masked:"))
    market = named["task_id"].split(":", 1)[1].rsplit(":", 2)[0]
    plant(monkeypatch, tmp_path, polymarket=[world.markets[market].series], world=world)
    with pytest.raises(ExcludedEventError, match="train_sft"):
        trainer.train_sft(str(sft), out=str(tmp_path / "out"))

    monkeypatch.syspath_prepend(str(ROOT / "scripts" / "train_v1"))
    sys.modules.pop("build_sft_seed", None)
    import build_sft_seed
    from implied.forecaster.splits import SPLITS_V1

    split = next(s for s in SPLITS_V1 if s.name == "train")
    task = type(t)(**{**json.loads(t.to_json()), "as_of": split.start_ts + 30 * DAY, "mode": "masked"})
    save_tasks([task], str(tmp_path / "train_masked.jsonl"))
    plant(monkeypatch, tmp_path, polymarket=[event], world=world)
    with pytest.raises(ExcludedEventError, match="load_train_tasks"):
        build_sft_seed.load_train_tasks(str(tmp_path), ["masked"])


def test_grpo_entry_point_raises(monkeypatch, tmp_path):
    pytest.importorskip("trl")
    trainer = no_model(monkeypatch)
    db = tmp_path / "universe.db"
    make_event_universe(seed=1, path=str(db)).close()
    w = World(MarketStore(str(db), readonly=True))
    plant(monkeypatch, tmp_path)
    tasks = draw(w)
    t = an_event_task(w, tasks)
    save_tasks(tasks, str(tmp_path / "tasks.jsonl"))
    plant(monkeypatch, tmp_path, polymarket=[w.markets[t.target_id].series], world=w)
    with pytest.raises(ExcludedEventError, match="train:"):
        trainer.train(str(db), str(tmp_path / "tasks.jsonl"), out=str(tmp_path / "out"))


# ----------------------------------------------------------------- the frozen files
def test_frozen_list_covers_the_whole_cohort_and_loads():
    out = ROOT / "eval" / "signal_confirm"
    cohort = json.loads((out / "cohort.json").read_text(encoding="utf-8"))
    x = exclusions.load_exclusions(out / "excluded_from_training.json")
    body = json.loads((out / "tasks.json").read_text(encoding="utf-8"))
    tasks = body["tasks"]
    assert len(cohort["events"]) == cohort["summary"]["events"] >= 250
    assert all(e["event"] in x.kalshi_events for e in cohort["events"])
    assert len(tasks) == cohort["summary"]["tasks"]
    assert all(t["truth"] is None and x.has_id(t["target_id"]) for t in tasks)
    assert all("price_at_as_of" not in t["meta"] for t in tasks)
    assert set(body["contexts"]) == {t["task_id"] for t in tasks}
    chosen = {e["event"] for e in cohort["events"]} | set(cohort["parameters"]["dropped_after_selection_d59"])
    for slug, event in builder().HAND_PM_TWINS.items():  # D-57
        assert event in chosen and slug in x.polymarket_events


# ----------------------------------------------------------------- twins and clusters
def event(key, text, date, start="2026-07-01", recurring=False):
    d = None if date is None else to_ts(date)
    return Event(key, text, to_ts(start), None if d is None else d + DAY, () if d is None else (d,), recurring)


def test_k3_rule_and_clusters():
    ev = [event("a", "Serbian parliamentary election winner", "2026-10-30"),
          event("b", "Serbian parliamentary election: the winner?", "2026-11-30"),
          event("c", "Serbian parliamentary election winner", "2027-12-31"),
          event("d", "Brazil inflation in October", "2026-10-30"),
          event("e", "Serbian parliamentary election winner", None),
          event("f", "Serbian parliamentary election winner", "2026-10-30", recurring=True)]
    X = tfidf([e.text for e in ev])
    found = {(i, j) for i, j, _ in pairs_above(X, range(6), range(6))}
    assert (0, 1) in found and (0, 3) not in found and (0, 0) not in found
    assert k3_match(ev[0], ev[1])
    assert not k3_match(ev[0], ev[2])  # more than 45 days apart
    assert not k3_match(ev[0], ev[4]) and k3_match(ev[0], ev[4], undated_ok=True)
    assert not k3_match(ev[0], event("g", ev[0].text, "2026-10-30", start="2026-10-31"))  # under a day of overlap
    assert situation_clusters(ev, X) == [0, 0, 2, 3, 4, 5]


# ----------------------------------------------------------------- the two narrow reads of kalshi.db
def events_db(path):
    from test_kalshi_world import A, SPORT, build_db

    build_db(path)
    c = sqlite3.connect(path)
    for column in ("title TEXT", "category TEXT", "tags TEXT"):
        if column.split()[0] not in {r[1] for r in c.execute("PRAGMA table_info(kalshi_series)")}:
            c.execute(f"ALTER TABLE kalshi_series ADD COLUMN {column}")
    c.execute("UPDATE kalshi_series SET category = 'Financials', tags = '[]'")
    c.execute("CREATE TABLE kalshi_events (event_ticker TEXT PRIMARY KEY, series_ticker TEXT, title TEXT, "
              "sub_title TEXT, open_time INTEGER, close_time INTEGER, recurring INTEGER, cap_pick INTEGER)")
    start = to_ts("2026-09-01")
    c.executemany("INSERT INTO kalshi_events VALUES (?,?,?,?,?,?,?,?)", [
        ("KXA-1", "KXA", "Ten year yield", "2026", start, 1795111111, 0, 0),
        ("KXS-1", "KXS", "Yield cup", "2026", start, 1795111111, 0, 0),
        ("KXC-9", "KXC", "Listed after the seal", "2026", to_ts("2026-12-02"), 1795111111, 0, 0)])
    c.commit()
    c.close()
    return path, A, SPORT


def test_load_kalshi_events_and_count_sealed(tmp_path):
    db, a, sport = events_db(tmp_path / "kalshi_events.db")
    events, report = load_kalshi_events(db)
    assert [e.ticker for e in events] == ["KXA-1"]
    (e,) = events
    assert e.category == "financials" and not e.recurring and a in e.market_ids and sport not in e.market_ids
    assert e.deadline == "2026-12-31"  # "before Jan 1, 2027" in the rules, not close_time
    assert report["events_opened_before_seal"] == 2 and report["sports"] == 1
    assert count_sealed(db, [a, "kalshi:KXA-1-T6", sport]) == 1
    assert count_sealed(db, []) == 0


# ----------------------------------------------------------------- selection
def builder():
    sys.path.insert(0, str(ROOT / "scripts" / "kalshi_confirm"))
    try:
        import build_cohort
    finally:
        sys.path.pop(0)
    return build_cohort


def test_draw_tasks_spacing_and_determinism():
    b = builder()
    days = {"m1": [d * DAY for d in range(0, 40)], "m2": [d * DAY for d in range(0, 40)]}
    got = b.draw_tasks("EV", days)
    assert got == b.draw_tasks("EV", days)
    assert len(got) == 4 and {m for m, _ in got} == {"m1", "m2"}
    stamps = sorted(d for _, d in got)
    assert all(y - x >= 7 * DAY for x, y in zip(stamps, stamps[1:]))
    assert len(b.draw_tasks("EV", {"m1": [0, DAY, 7 * DAY]})) == 2


def test_select_keeps_every_cluster_under_the_share():
    b = builder()
    drawn = {f"e{i:03d}": [("m", d) for d in range(4)] for i in range(400)}
    cluster = {e: "big" if i < 100 else e for i, e in enumerate(drawn)}
    chosen, cap, trimmed = b.select(sorted(drawn, key=b.order_key), drawn, cluster)
    total = sum(map(len, chosen.values()))
    big = sum(len(v) for e, v in chosen.items() if cluster[e] == "big")
    assert len(chosen) == 300 and big <= 0.02 * total and big <= cap
    assert trimmed["tasks_cut_by_cap"] > 0
    assert b.select(sorted(drawn, key=b.order_key), drawn, cluster)[0] == chosen
