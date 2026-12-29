"""Amendment 6: forecasts for the test questions without the answers, and the study inside the training months (made-up data, CPU)."""

import ast
import datetime as dt
import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("peft")
from implied.outcome_model import data as D, final as F, infer as I, models as MO, study as S, testset as X, trainer as T  # noqa: E402
from implied.outcome_model.scoring import logit, sigmoid  # noqa: E402
from implied.outcome_model.synthetic import write_dataset  # noqa: E402

HUB = Path(os.environ.get("HF_HOME", r"E:\priced-in-pc\hf-cache")) / "hub"
tiny = pytest.mark.skipif(not (HUB / "models--trl-internal-testing--tiny-Qwen2ForCausalLM-2.5").is_dir(),
                          reason="the tiny model is not in the offline cache")
SRC = Path(X.__file__).parent


def spy_on_answers(monkeypatch):
    """Every file opened through open() or Path.read_text that belongs to the locked answers."""
    seen, real, text = [], open, Path.read_text

    def spy(file, *a, **k):
        if "LOCKED" in str(file) or "labels_test" in str(file) or "yardstick_test" in str(file):
            seen.append(str(file))
        return real(file, *a, **k)

    monkeypatch.setattr("builtins.open", spy)
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: (seen.append(str(self)) if "LOCKED" in str(self) else None, text(self, *a, **k))[1])
    return seen


def test_neither_module_names_the_locked_answers():
    for name in ("testset.py", "study.py"):
        words = [n.value for n in ast.walk(ast.parse((SRC / name).read_text(encoding="utf-8"))) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
        assert not [w for w in words if "test_LOCKED" in w or "labels_test" in w or "yardstick_test" in w], name
    with pytest.raises(D.DataError):
        D.load_labels("anything", "test", [])


@tiny
def test_test_forecasts_never_open_the_answers_and_go_on(tmp_path, monkeypatch):
    ds = write_dataset(tmp_path / "ds", sizes=(60, 40, 30), long=False)
    for size in ("1.7b", "4b"):
        monkeypatch.setitem(MO.MODELS, size, MO.MODELS["tiny"])
    monkeypatch.setattr(I, "SAMPLING", {"samples": 2, "temperature": 0.7, "top_p": 0.95, "max_new_tokens": 4})
    runs = tmp_path / "runs"
    store = X.G.Store(D.version_of(ds), runs, tmp_path / "looks.jsonl")
    MO.write_json(store.dir / "baseline.json", {"name": "B1", "train": {}, "tune": {}})
    seen = spy_on_answers(monkeypatch)
    rows = D.primary(D.load_test_rows(ds))
    monkeypatch.setitem(X.GROUPS, "direct", ("U2",))
    monkeypatch.setitem(X.GROUPS, "core", ("U3",))
    for g in ("cpu", "direct", "core"):
        assert X.make(ds, g, runs=runs, ledger=store.ledger, device="cpu")["rows"] == len(rows)
    out = store.dir / "TEST"
    for m in ("B0", "B1", "B2", "B3", "B4", "constant", "U2", "U3"):
        p = X.read(out / f"{m}.jsonl")
        assert set(p) == {r["row_id"] for r in rows} and all(0 <= v <= 1 for v in p.values()), m
    assert len(set(X.read(out / "constant.jsonl").values())) == 1
    # a model that never writes a readable number gets the topic's starting rate (plan, section 3)
    raw = {x["row_id"]: x["p"] for x in MO.read_jsonl(out / "U3.raw.jsonl")}
    filled = X.read(out / "U3.jsonl")
    assert any(v is None for v in raw.values())
    assert all(filled[r["row_id"]] == pytest.approx(X.B.topic_rate(r)) for r in rows if raw[r["row_id"]] is None)
    before = (out / "U3.raw.jsonl").read_bytes()
    X.make(ds, "core", runs=runs, ledger=store.ledger, device="cpu")
    assert (out / "U3.raw.jsonl").read_bytes() == before and not seen
    assert not store.ledger.exists()  # no look


def test_the_candidate_needs_three_scored_seeds(tmp_path):
    ds = write_dataset(tmp_path / "ds", sizes=(10, 10, 10), long=False)
    (tmp_path / "looks.jsonl").write_text(json.dumps({"config": "G2", "dataset": D.version_of(ds)}) + "\n")
    with pytest.raises(SystemExit, match="three scored seeds"):
        X.freeze(ds, "nowhere", "abc", tmp_path / "z.json", runs=tmp_path, ledger=tmp_path / "looks.jsonl")


# ---------------------------------------------------------------- the study
def rows_and_labels():
    rows, labels = [], {}

    def add(e, c, as_of, deadline, settled):
        rid = f"{e}:{as_of}"
        rows.append({"row_id": rid, "event_id": e, "cluster_id": c, "as_of": as_of, "deadline": deadline})
        labels[rid] = {"outcome": 1, "settled_ts": dt.datetime.fromisoformat(settled).replace(tzinfo=dt.timezone.utc).timestamp()}

    add("old", "a", "2026-01-02", "2026-01-20", "2026-01-21")
    add("late-answer", "b", "2026-01-02", "2026-01-31", "2026-02-02")  # settled after the first day of block 1
    add("same-cluster", "v", "2026-01-02", "2026-01-20", "2026-01-21")  # shares a cluster with a scored event
    add("scored", "v", "2026-02-10", "2026-03-01", "2026-03-02")
    add("half-in", "h", "2026-01-25", "2026-02-10", "2026-02-11")
    return rows, labels


def test_a_block_learns_only_from_what_was_settled_before_it():
    rows, labels = rows_and_labels()
    fit, val = S.split_block(rows, labels, "1")
    assert {r["event_id"] for r in fit} == {"old"} and {r["event_id"] for r in val} == {"scored"}
    start = dt.datetime(2026, 2, 1, tzinfo=dt.timezone.utc).timestamp()
    assert all(labels[r["row_id"]]["settled_ts"] < start for r in fit)


def test_subsets_are_nested_and_differ_between_seeds():
    rows = [{"event_id": f"e{i // 2}", "row_id": i} for i in range(400)]
    at = {k: {r["event_id"] for r in S.subset(rows, 1 / k, 0)} for k in (1, 2, 4, 8)}
    assert at[8] < at[4] < at[2] < at[1] and [len(at[k]) for k in (1, 2, 4, 8)] == [200, 100, 50, 25]
    assert at[4] != {r["event_id"] for r in S.subset(rows, 0.25, 1)}


def test_the_factor_finds_a_correction_that_is_too_strong():
    rng = np.random.default_rng(3)
    base, corr = rng.normal(-1, 0.7, 6000), rng.normal(0, 1.5, 6000)
    c = [str(i) for i in range(3000)] * 2
    for deserved in (1.0, 0.4, 0.0):
        y = (rng.random(6000) < sigmoid(base + deserved * corr)).astype(float)
        f = S.factor(base, corr, y, c, draws=200)
        assert abs(f["factor"] - deserved) < 0.12 and f["lo"] < deserved < f["hi"]


def test_a_correction_that_repairs_the_size_of_the_rule_counts_as_deserved():
    """Found in review: with a free slope on the rule, this perfect repair got a factor of 0."""
    rng = np.random.default_rng(4)
    true = rng.normal(-0.8, 1.0, 6000)
    base, corr = 2 * true, -true + rng.normal(0, 0.05, 6000)
    y = (rng.random(6000) < sigmoid(true)).astype(float)
    f = S.factor(base, corr, y, [str(i) for i in range(6000)], draws=200)
    assert f["lo"] < 1 < f["hi"] and f["factor"] > 0.8 and f["beyond a rescaled rule"]["lo"] < 0 < f["beyond a rescaled rule"]["hi"]


@tiny
def test_the_study_runs_and_reports_without_touching_tuning(tmp_path, monkeypatch):
    ds = write_dataset(tmp_path / "ds", sizes=(260, 20, 20), long=False)
    monkeypatch.setattr(S, "RUNS", {"M17": (S._M17, "12", 1.0), "M17x2": (S._M17, "2", 0.5), "N17": (S._N17, "12", 1.0)})
    monkeypatch.setitem(MO.MODELS, "1.7b", MO.MODELS["tiny"])
    real = T.Config
    monkeypatch.setattr(T, "Config", lambda **kw: real(**{**kw, "epochs": 1, "rows_per_step": 32}))
    monkeypatch.setattr(S, "factor", lambda *a, **k: {"factor": 0.5})
    opened, load = [], D.load_rows
    monkeypatch.setattr(D, "load_rows", lambda f, split: (opened.append(split), load(f, split))[1])
    seen, out = spy_on_answers(monkeypatch), tmp_path / "STUDY"
    for name in ("M17", "M17x2"):
        for s in S.SEEDS:
            d = S.run(ds, name, s, out, device="cpu")
            assert all(b["status"] == "ok" for b in d["blocks"].values())
    r = S.report(ds, out)
    assert set(r["settings"]) == {"M17", "M17x2"} and r["not finished"] == ["N17"]
    m = r["settings"]["M17"]
    assert m["events"] == sum(len(D.primary(S.split_block(load(ds, "train"), D.load_labels(ds, "train", load(ds, "train")), b)[1])) for b in "12")
    assert m["minus the counting rule"]["diff"] == pytest.approx(m["brier"] - m["counting rule"])
    assert "M17: all events minus half of them (block 2)" in r and set(opened) == {"train"} and not seen


def test_the_scorer_shows_the_other_comparisons_as_description(tmp_path):
    from test_outcome_model_ladder import frozen

    _, path, mark = frozen(tmp_path)
    z = json.loads(path.read_text())
    path.write_text(json.dumps({**z, "beside_p1": ["nobody"]}))
    with pytest.raises(SystemExit, match="not among the methods"):
        F.run(path, True, marker=mark, check_git=False)
    assert not mark.exists()
    path.write_text(json.dumps({**z, "beside_p1": ["ref"]}))
    out = F.run(path, True, marker=mark, check_git=False)
    assert out["candidate against (descriptive)"]["ref"]["diff"] == pytest.approx(out["P1 training helps"]["diff"])
    every = out["every method minus the baseline (descriptive, many comparisons, no claims)"]
    assert set(every) == {"T4", "ref"} and every["T4"]["diff"] == pytest.approx(out["P2 the model adds something"]["diff"])
    assert logit(0.5) == 0


def test_the_freeze_names_the_candidate_of_section_7_and_writes_both_files(tmp_path):
    ds = write_dataset(tmp_path / "ds", sizes=(10, 10, 10), long=False)
    v, ledger = D.version_of(ds), tmp_path / "looks.jsonl"
    ledger.write_text("".join(json.dumps({"config": c, "dataset": v, "adapter_sha256": c * 20}) + "\n" for c in ("G2", "G2-s1", "G2-s2")))
    store = X.G.Store(v, tmp_path / "runs", ledger)
    MO.write_json(store.dir / "baseline.json", {"name": "B1"})
    for n in [n for g in X.GROUPS.values() for n in g] + list(X.DERIVED):
        X._write(store.dir / "TEST" / f"{n}.jsonl", {"a": 0.5})
    z = X.freeze(ds, tmp_path / "locked", "abc", tmp_path / "TEST_FREEZE.json", runs=tmp_path / "runs", ledger=ledger)
    assert (z["candidate"], z["p1_reference"], z["p2_reference"], z["beside_p1"]) == ("G2", "C3", "B1", ["U3"]) and len(z["methods"]["G2"]["files"]) == 3
    text = (tmp_path / "TEST_FREEZE.md").read_text(encoding="utf-8")
    assert all(f"| {n} |" in text for n in z["methods"]) and "amendment 7" in text and "G2-s1" in z["adapters"]
    with pytest.raises(SystemExit, match="another configuration"):
        ledger.write_text(ledger.read_text() + json.dumps({"config": "best-s1", "dataset": v}) + "\n")
        X.freeze(ds, "x", "abc", tmp_path / "y.json", runs=tmp_path / "runs", ledger=ledger)
