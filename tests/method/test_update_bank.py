"""WS-4d: the mid-week update bank (bank/update.py) on the replayed Kalshi fixture."""

import json
from pathlib import Path

import pytest

from implied.method import seal
from implied.method.bank import kalshi_live, pilot, update
from implied.method.bank.tasks import read_targets, read_tasks
from implied.method.runners import prompts
from tests.method.test_pilot_sample import AS_OF, DAY, write_raw

KW = dict(planned_pulls=1, total_questions=8, total_clusters=6, crypto_each=0, tune=frozenset(), say=lambda *a: None)


def _rec(task: dict, q: float, runner: str = "fixture") -> dict:
    return {"record_id": task["task_id"] + "__fixture-runner", "q": q, "as_of": task["as_of"], "mode": "forecast",
            "question": {"question_id": task["market_id"], "market_ticker": task["ticker"],
                         "event_ticker": task["event_ticker"]}, "log": {"runner_id": runner, "model": "m"}}


def _jsonl(p: Path, rows) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return p


@pytest.fixture
def asof_batch(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "CANDIDATE_DIR", tmp_path / "no-committed-folder")
    doc = pilot.build_pilot_pull(tmp_path / "out", tmp_path / "cand", as_of=AS_OF, seed=3,
                                 fetch=kalshi_live.ReplayFetcher(write_raw(tmp_path / "raw1")), **KW)
    bank = Path(doc["out"])
    tasks = read_tasks(bank, "forecast")
    assert len(tasks) >= 2
    b_dir = tmp_path / "runs" / "asof-b"
    g_dir = tmp_path / "runs" / "asof-g0"
    _jsonl(b_dir / "records.jsonl", [_rec(t, 0.111) for t in tasks])
    _jsonl(g_dir / "records.jsonl", [_rec(t, 0.777, "fixture-g0") for t in tasks[1:]])  # G0 missed the first question
    return {"bank": bank, "tasks": tasks, "b": b_dir, "g0": g_dir, "tmp": tmp_path}


def _update(ab, **kw):
    raw = write_raw(ab["tmp"] / "raw_u", AS_OF + 3 * DAY)
    return update.build_update_bank(ab["bank"], {"b": ab["b"], "g0": ab["g0"]}, ab["tmp"] / "updates",
                                    as_of=AS_OF + 3 * DAY, fetch=kalshi_live.ReplayFetcher(raw), say=lambda *a: None, **kw)


def test_per_arm_banks_carry_only_their_own_record_and_the_original_due(asof_batch):
    m = _update(asof_batch)
    n = len(asof_batch["tasks"])
    assert m["counts"]["b"] == {"tasks": n, "no_prior": 0} and m["counts"]["g0"] == {"tasks": n - 1, "no_prior": 1}
    out = Path(m["out"])
    for arm, q in (("b", 0.111), ("g0", 0.777)):
        text = (out / arm / "tasks" / "forecast.jsonl").read_text(encoding="utf-8")
        assert str(q) in text and str({"b": 0.777, "g0": 0.111}[arm]) not in text  # never the other arm's q
        tasks = read_tasks(out / arm, "forecast")
        targets = {t["task_id"]: t for t in read_targets(out / arm)}
        orig = {t["ticker"]: t for t in asof_batch["tasks"]}
        orig_targets = {t["task_id"]: t for t in read_targets(asof_batch["bank"])}
        for t in tasks:
            o = orig[t["ticker"]]
            assert t["prior_record"]["record_id"].startswith(o["task_id"]) and t["as_of_ts"] == AS_OF + 3 * DAY
            assert t["task_id"] != o["task_id"] and t["bank_id"] == m["update_id"]
            due0 = next(s["due_utc"] for s in orig_targets[o["task_id"]]["targets"] if s["kind"] == "price_t_plus_7")
            tg = targets[t["task_id"]]
            assert next(s["due_utc"] for s in tg["targets"] if s["kind"] == "price_t_plus_7") == due0
            assert t["horizon_days"] == 4 and f"update_of:{o['task_id']}" in tg["notes"]
            assert tg["baselines"]["no_change"] == t["visible_price"]["price"]
            assert tg["cluster_id"] == orig_targets[o["task_id"]]["cluster_id"]


def test_prompt_shows_the_prior_record_as_an_update(asof_batch):
    m = _update(asof_batch)
    t = read_tasks(Path(m["out"]) / "b", "forecast")[0]
    text = prompts.task_section(t, "fixture-runner", "m", "out.json")
    assert "Earlier record (this is an UPDATE)" in text and "change_log" in text and "0.111" in text
    plain = read_tasks(asof_batch["bank"], "forecast")[0]
    assert "Earlier record" not in prompts.task_section(plain, "fixture-runner", "m", "out.json")


def test_refusals(asof_batch):
    with pytest.raises(ValueError, match="after"):
        update.build_update_bank(asof_batch["bank"], {"b": asof_batch["b"]}, asof_batch["tmp"] / "u0", as_of=AS_OF,
                                 fetch=kalshi_live.ReplayFetcher(write_raw(asof_batch["tmp"] / "r0")), say=lambda *a: None)
    m = _update(asof_batch)
    with pytest.raises(ValueError, match="update bank"):
        update.build_update_bank(Path(m["out"]) / "b", {"b": asof_batch["b"]}, asof_batch["tmp"] / "u2",
                                 as_of=AS_OF + 4 * DAY,
                                 fetch=kalshi_live.ReplayFetcher(write_raw(asof_batch["tmp"] / "r2", AS_OF + 4 * DAY)),
                                 say=lambda *a: None)
    with pytest.raises(FileExistsError):
        _update(asof_batch)
    with pytest.raises(seal.SealError, match="outside the sealed store"):
        _update(asof_batch, sealed=True)


def test_prior_record_only_in_forecast_mode():
    from implied.method.bank.tasks import Task
    with pytest.raises(ValueError, match="prior_record"):
        Task.model_validate({"task_id": "x", "bank_id": "b", "bank_version": "v", "mode": "hidden_price", "as_of": "a",
                             "as_of_ts": 1, "venue": "kalshi", "market_id": "kalshi:T", "ticker": "T",
                             "event_ticker": "E", "question": {"text": "q", "resolution_criteria": "r", "edge_cases": [],
                                                               "deadline": None, "deadline_source": "", "close_time": None,
                                                               "expiration_time": None, "settlement_sources": [],
                                                               "event_title": None},
                             "family": None, "visible_price": None, "anchor": None, "denied_tickers": ["T"],
                             "horizon_days": None, "instructions": "i", "prior_record": {"q": 0.5}})


def test_sealed_update_stays_in_the_store_and_returns_counts_only(asof_batch):
    import shutil
    root = seal.sealed_root()
    sb = root / "banks" / ("fixture-" + asof_batch["bank"].name)
    shutil.copytree(asof_batch["bank"], sb)
    rb, rg = root / "runs" / "fx-asof-b", root / "runs" / "fx-asof-g0"
    shutil.copytree(asof_batch["b"], rb)
    shutil.copytree(asof_batch["g0"], rg)
    raw = write_raw(asof_batch["tmp"] / "raw_s", AS_OF + 3 * DAY)
    m = update.build_update_bank(sb, {"b": rb, "g0": rg}, asof_batch["tmp"] / "ignored", as_of=AS_OF + 3 * DAY,
                                 fetch=kalshi_live.ReplayFetcher(raw), sealed=True, say=lambda *a: None)
    assert set(m) == {"update_version", "update_id", "orig_bank_id", "as_of", "sealed", "arms", "counts", "skipped",
                      "orig_tasks"}
    assert "0.111" not in json.dumps(m)
    assert (root / "banks" / m["update_id"] / "b" / "tasks" / "forecast.jsonl").is_file()
    assert not (asof_batch["tmp"] / "ignored").exists()


# ---- the daily loop: a seeded subset, and each update follows the last one
def test_the_daily_subset_is_the_same_every_day_and_follows_the_latest_record(asof_batch, monkeypatch):
    monkeypatch.setattr(update, "_refused_ids", lambda d: set())                # the fixture records are no full records
    ids = [t["task_id"] for t in asof_batch["tasks"]]
    assert update.subset_of(ids, 2, "s") == update.subset_of(ids[::-1], 2, "s") and len(update.subset_of(ids, 2, "s")) == 2
    assert len({frozenset(update.subset_of(ids, 1, str(k))) for k in range(40)}) > 1
    tmp, seen = asof_batch["tmp"], []
    arms = {"b": [asof_batch["b"]]}
    for day in (1, 2):
        raw = write_raw(tmp / f"raw_d{day}", AS_OF + day * DAY)
        m = update.build_update_bank(asof_batch["bank"], arms, tmp / "daily", as_of=AS_OF + day * DAY, subset=2, seed="s",
                                     fetch=kalshi_live.ReplayFetcher(raw), say=lambda *a: None)
        tasks = read_tasks(Path(m["out"]) / "b", "forecast")
        seen.append({t["ticker"] for t in tasks})
        assert m["counts"]["b"]["tasks"] == 2 and m["orig_tasks"] == 2 and "daily UPDATE" in tasks[0]["instructions"]
        assert {t["prior_record"]["q"] for t in tasks} == {0.111 if day == 1 else 0.222}
        assert all(t["prior_record"]["as_of"] in t["instructions"] for t in tasks)
        d = tmp / "runs" / f"daily{day}"
        _jsonl(d / "records.jsonl", [_rec(t, 0.222) for t in tasks])
        arms["b"].insert(0, d)                                   # the order of the folders does not matter, the time does
    assert seen[0] == seen[1]


def test_the_subset_is_refused_for_the_confirm_stream_and_without_a_seed(asof_batch):
    with pytest.raises(seal.SealError, match="explore"):
        _update(asof_batch, sealed=True, subset=2, seed="s")
    with pytest.raises(ValueError, match="seed"):
        _update(asof_batch, subset=2)


def test_an_arm_never_gets_the_other_arms_record(asof_batch):
    raw = write_raw(asof_batch["tmp"] / "raw_x", AS_OF + 3 * DAY)
    for arms in ({"b": [asof_batch["b"], asof_batch["g0"]]}, {"b": asof_batch["b"], "g0": asof_batch["b"]}):
        with pytest.raises(ValueError, match="mix the arms"):
            update.build_update_bank(asof_batch["bank"], arms, asof_batch["tmp"] / "mix", as_of=AS_OF + 3 * DAY,
                                     fetch=kalshi_live.ReplayFetcher(raw), say=lambda *a: None)


def test_a_flagged_or_unscanned_record_is_not_handed_on(asof_batch):
    b, ids = asof_batch["b"], [t["task_id"] for t in asof_batch["tasks"]]
    rid = [json.loads(x)["record_id"] for x in (b / "records.jsonl").read_text(encoding="utf-8").split("\n") if x]
    assert update._refused_ids(b) == set(rid)                    # never scanned
    scan = [{"record_id": r, "flag": k == 0, "reasons": [], "scanned": True} for k, r in enumerate(rid)]
    (b / "leaks-1.json").write_text(json.dumps({"records": scan}), encoding="utf-8")
    assert update._refused_ids(b) == {rid[0]}
    old = (b / "records.jsonl").read_bytes()
    rows = [json.loads(x) for x in old.decode("utf-8").split("\n") if x]
    scan[1]["record_hash"], rows[1]["chain"] = "A" * 64, {"hash": "B" * 64}                   # made again after its scan
    (b / "leaks-1.json").write_text(json.dumps({"records": scan}), encoding="utf-8")
    (b / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert update._refused_ids(b) == {rid[0], rid[1]}
    (b / "records.jsonl").write_bytes(old)
    got = update.prior_records(b, set(ids), False, refused=update._refused_ids)
    assert len(got) == len(rid) - 1 and len(update.prior_records(b, set(ids), False)) == len(rid)
