"""The whole ladder on made-up data with the tiny random model on the CPU, its gates, and the final scorer."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("peft")
from implied.outcome_model import data as D, final as F, infer as I, jobs as J, ladder as G, looks as L, models as MO, trainer as T  # noqa: E402
from implied.outcome_model.synthetic import write_dataset  # noqa: E402

HUB = Path(os.environ.get("HF_HOME", r"E:\priced-in-pc\hf-cache")) / "hub"
tiny = pytest.mark.skipif(not (HUB / "models--trl-internal-testing--tiny-Qwen2ForCausalLM-2.5").is_dir(),
                          reason="the tiny model is not in the offline cache")


def headline_free(ds):
    import hashlib
    m = json.loads((ds / "manifest.json").read_text())
    for name in ("rows_train.jsonl", "rows_tune.jsonl", "rows_test.jsonl"):
        rows = [json.loads(x) for x in (ds / name).read_text().splitlines()]
        text = "".join(json.dumps(dict(r, prompt=r["prompt_nonews"], text_news=""), sort_keys=True) + "\n" for r in rows).encode()
        (ds / name).write_bytes(text)
        m["files_sha256"][name] = hashlib.sha256(text).hexdigest()
    (ds / "manifest.json").write_text(json.dumps({**m, "headlines": False}))
    return ds


@tiny
def test_the_ladder_from_rung_1_to_7(tmp_path, monkeypatch):
    ds = headline_free(write_dataset(tmp_path / "ds", sizes=(60, 40, 5), long=False))
    with_news = write_dataset(tmp_path / "news", sizes=(60, 40, 5), long=False)
    for size in ("1.7b", "4b"):
        monkeypatch.setitem(MO.MODELS, size, MO.MODELS["tiny"])
    monkeypatch.setattr(I, "SAMPLING", {"samples": 2, "temperature": 0.7, "top_p": 0.95, "max_new_tokens": 4})
    monkeypatch.setattr(J, "RUNG3_EVENTS", 40)

    def fake_ollama(rows, out, **kw):
        MO.append_jsonl(out, [{"row_id": r["row_id"], "p": r["features"]["share_yes"], "readable": 2, "parts": [r["features"]["share_yes"]] * 2} for r in rows])
        return {}

    monkeypatch.setattr(I, "reasoned_ollama", fake_ollama)
    real = T.Config
    monkeypatch.setattr(T, "Config", lambda **kw: real(**{**kw, "epochs": 1}))
    ctx = J.Context(ds, tmp_path / "runs", tmp_path / "looks.jsonl", "cpu")

    assert J.run(ctx, "T2")["status"] == "skipped"  # rung 1 has not chosen the baseline
    assert J.run(ctx, "TX")["status"] == "skipped"
    (ctx.store.folder("T2") / "resolved.json").unlink()  # what the first T2 left behind
    d = J.run(ctx, "rung1")
    assert d["status"] == "ok" and d["baseline"] == min(d["lines"], key=lambda c: d["lines"][c]["official"]["brier"])
    base = ctx.store.baseline()
    assert set(base["train"]) == {r["row_id"] for r in ctx.train} and set(base["tune"]) == {r["row_id"] for r in ctx.tune}
    for u in ("U1", "U2", "U3", "U4", "U5"):
        assert J.run(ctx, u)["status"] == "ok", u
    assert set(J.run(ctx, "rung3")["lines"]) == {"C2", "C3", "C4", "C5", "S"}
    for t in ("T1", "T2", "T3", "T4", "TX"):
        assert J.run(ctx, t)["status"] == "ok", t
    x = json.loads((ctx.store.folder("TX") / "done.json").read_text())
    better = min(("T1", "T2"), key=ctx.store.brier)
    assert x["look"]["settings"]["anchor"] == G.TRAINED[better][1] and x["look"]["settings"]["target"] == "shuffled" and "leak_check" in x
    if not x["leak_check"]["stop"]:
        # the gates' answers follow from the ledger alone
        best4, others = min(("T1", "T2", "T3", "T4"), key=ctx.store.brier), [c for c in G.RUNG1_TO_3 if ctx.store.brier(c)]
        s = J.run(ctx, "best-s1")
        assert s["status"] == ("ok" if ctx.store.brier(best4) < min(map(ctx.store.brier, others)) else "skipped")
        arm = J.Context(with_news, tmp_path / "runs", tmp_path / "looks.jsonl", "cpu", main=ds)
        assert J.run(arm, "HU")["status"] == "ok"
        h = J.run(arm, "HT")
        best = min(("T1", "T2", "T3", "T4"), key=ctx.store.brier)
        assert h["status"] == "ok" and h["like"] == best and {"HU", best} <= set(h["against"])
        assert h["training"]["config"]["field"] == "prompt" and h["training"]["config"]["anchor"] == G.TRAINED[best][1]
        lines = ctx.store.lines()
        assert lines["HT"]["dataset"] == lines["U2"]["dataset"] and lines["HT"]["rows_version"] != lines["U2"]["rows_version"]
        assert J.run(arm, "HT-s1")["status"] == ("ok" if ctx.store.brier("HT") < min(
            v for c, v in ((c, x["official"]["brier"]) for c, x in lines.items()) if c not in ("HT", "TX") and "-s" not in c) else "skipped")
        with pytest.raises(SystemExit, match="--main"):
            J.run(ctx, "HU")
        assert J.run(ctx, "A")["status"] == "ok"
    n = len(L.read(ctx.store.ledger))
    assert J.run(ctx, "T1")["status"] == "ok" and len(L.read(ctx.store.ledger)) == n  # doing it again costs no look


def test_a_model_that_says_yes_to_everything_can_still_be_calibrated(tmp_path):
    """Amendment 5: every answer is above 0.99, so as scored it is one constant, but the answers still order the questions."""
    ctx = J.Context(headline_free(write_dataset(tmp_path / "ds", sizes=(60, 40, 5), long=False)), tmp_path / "runs", tmp_path / "looks.jsonl", "cpu")
    J.rung1(ctx)
    ctx.store.folder("U4").mkdir()
    rng, z = np.random.default_rng(1), {}
    for part, rows in (("train", ctx.train), ("tune", ctx.tune)):
        y = D.load_labels(ctx.folder, part, rows)
        z[part] = {r["row_id"]: 8.5 + 1.5 * y[r["row_id"]]["outcome"] + rng.normal() for r in rows}
        MO.append_jsonl(ctx.store.folder("U4") / f"{part}.jsonl", [{"row_id": k, "p": float(1 / (1 + np.exp(-v)))} for k, v in z[part].items()])
    path = ctx.store.folder("U4") / "tune.jsonl"
    assert min(I.collect(path, ctx.tune, raw=True).values()) > 0.99 and set(I.collect(path, ctx.tune).values()) == {0.99}
    u = ctx.score("U4", I.collect(path, ctx.tune), 2, raw=I.collect(path, ctx.tune, raw=True))
    assert u["official"]["auc"] == 0.5 and u["official_crossfit"]["auc"] > 0.6
    c = J.rung3(ctx)["lines"]["C4"]["official"]
    assert c["auc"] > 0.7 and c["brier"] < u["official"]["brier"] and max(ctx.store.forecasts("C4").values()) <= 0.99
    # the final scorer: the same calibration on the same file, and a regression with a second forecast
    from implied.distill.manifest import sha256_file
    fit, official = json.loads((ctx.store.folder("C4") / "fit.json").read_text()), D.primary(ctx.tune)
    f = {"path": str(path), "sha256": sha256_file(path)}
    got = F._forecasts({"files": [f], "calibration": fit}, official)[0]
    assert np.allclose(got, [ctx.store.forecasts("C4")[r["row_id"]] for r in official])
    two = F._forecasts({"files": [f], "calibration": {"coef": [0.5, 0.5], "intercept": 0.0}, "columns": [f]}, official)[0]
    assert np.allclose(two, F._forecasts({"files": [f]}, official)[0]) and set(two) == {0.99}
    with pytest.raises(SystemExit, match="does not fit"):
        F._forecasts({"files": [f], "calibration": fit, "columns": [f]}, official)


def fake_store(tmp_path, scores):
    led = tmp_path / "looks.jsonl"
    led.write_text("".join(json.dumps({"config": c, "dataset": "v", "official": {"brier": b, "auc": a}}) + "\n"
                           for c, (b, a) in scores.items()))
    return G.Store("v", tmp_path / "runs", led)


def test_gates(tmp_path):
    s = {"B2": (0.20, .7), "U3": (0.25, .61), "T1": (0.21, .7), "T2": (0.195, .7), "T3": (0.23, .7), "T4": (0.199, .7)}
    st = fake_store(tmp_path, s)
    assert G.gate_seeds(st) == "T2" and "0.61" in G.gate_g1(st)
    assert G.resolve_training("T5", st)["anchor"] == "baseline" and G.resolve_training("T5", st)["lr"] == 3e-5
    assert G.resolve_training("TX", st) == {**G.resolve_training("TX", st), "anchor": "baseline", "target": "shuffled", "size": "1.7b"}
    with pytest.raises(G.Gate, match="does not beat B2"):
        G.gate_seeds(fake_store(tmp_path, {**s, "T2": (0.2, .7), "T4": (0.2, .7)}))
    with pytest.raises(G.Gate, match="0.60"):
        G.gate_g1(fake_store(tmp_path, {**s, "U3": (0.2, .599)}))
    with pytest.raises(G.Gate, match="less than 0.005"):
        G.gate_g2(fake_store(tmp_path, {"G1": (0.216, .6), "U7": (0.22, .6)}))
    assert G.gate_g2(fake_store(tmp_path, {"G1": (0.214, .6), "U7": (0.22, .6)}))


def test_looks_are_kept_for_the_more_important_runs(tmp_path):
    # after rungs 1 to 3 and T1 to T4 with TX, 20 looks are used
    names = [c for _, cs in G.LOOKS[:12] for c in cs]
    assert len(names) == 20
    st = fake_store(tmp_path, {c: (.2, .7) for c in names})

    def over(*jobs):
        for j in jobs:
            (st.dir / j).mkdir(parents=True, exist_ok=True)
            (st.dir / j / "done.json").write_text("{}")

    over(*(n for n, _ in G.LOOKS[:12]))
    for j in ("best-s1", "G1", "HT-s2", "A", "T5", "T6"):  # these use up exactly 30
        st.check_budget(j)
    with pytest.raises(G.Gate, match="reserved"):
        st.check_budget("U7")
    over("best-s1", "best-s2", "HT-s1", "HT-s2")  # the gates said no: four looks are free again
    for j in ("U7", "G2", "G2-s1", "G2-s2"):
        st.check_budget(j)


def test_leak_stop_stops_everything(tmp_path):
    v = G.leak_check({"official": {"brier": .2}}, {"brier": .24, "name": "B2"}, {"diff": -.04, "lo": -.06, "hi": -.01})
    assert v["stop"] and not G.leak_check({"official": {"brier": .2}}, {"brier": .21, "name": "B2"}, {"diff": -.004, "lo": -.03, "hi": .01})["stop"]
    assert G.leak_check({"official": {"brier": .2}}, {"brier": .206, "name": "B2"}, {"diff": -.006, "lo": -.03, "hi": .01})["stop"]
    st = fake_store(tmp_path, {})
    st.dir.mkdir(parents=True)
    (st.dir / "STOP_LEAK.json").write_text("{}")
    with pytest.raises(G.Gate, match="leaking"):
        st.check_leak_stop()


def test_snapshot_takes_headline_rows_and_leaves_the_locked_answers(tmp_path, capsys):
    import hashlib
    import importlib.util
    spec = importlib.util.spec_from_file_location("run_ladder", Path(__file__).resolve().parents[1] / "scripts/outcome_model/run.py")
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    ds = write_dataset(tmp_path / "ds", sizes=(20, 10, 5), long=False)
    m = json.loads((ds / "manifest.json").read_text())
    (ds / "manifest.json").write_text(json.dumps({**m, "version": "v", "code_commit": "c", "headlines": False}))
    (ds / "with_headlines").mkdir()
    files = {}
    for s in ("train", "tune", "test"):
        text = (ds / f"rows_{s}.jsonl").read_text().replace("Analysts see", "Analysts now see").encode()
        (ds / "with_headlines" / f"rows_{s}.jsonl").write_bytes(text)
        files[f"rows_{s}.jsonl"] = hashlib.sha256(text).hexdigest()
    (ds / "with_headlines" / "manifest.json").write_text(json.dumps(
        {"version": "v", "code_commit": "d", "headlines": True, "built_from": m["files_sha256"], "files_sha256": files}))

    class A:
        to = str(tmp_path / "snap")

    seen = []
    for src in (ds, ds / "with_headlines"):
        A.source = str(src)
        assert run.snapshot(A) == 0
        new = [p for p in Path(A.to).iterdir() if p not in seen]
        assert len(new) == 1 and not list(new[0].rglob("*LOCKED*")) and D.manifest_hash(new[0], "labels_test.jsonl")
        seen += new
    ctx = J.Context(seen[1], tmp_path / "runs", tmp_path / "l.jsonl", "cpu")
    assert ctx.headlines and "Analysts now see" in ctx.train[0]["prompt"] and ctx.field("prompt") == "prompt"
    assert J.Context(seen[0], tmp_path / "runs", tmp_path / "l.jsonl", "cpu").field("prompt") == "prompt_nonews"


# ---------------------------------------------------------------- final scorer (made-up answers)
def frozen(tmp_path):
    from implied.distill.manifest import sha256_file
    ds = write_dataset(tmp_path / "ds", sizes=(20, 20, 200), long=False)
    rows = D.load_test_rows(ds)
    chance = {json.loads(x)["row_id"]: json.loads(x)["own_price"] for x in open(ds / "test_LOCKED" / "yardstick_test.jsonl")}
    methods = {}
    for name, f in {"T4": lambda c: c, "ref": lambda c: 0.5, "B2": lambda c: 0.45}.items():
        files = []
        for s in range(3 if name == "T4" else 1):
            p = tmp_path / f"{name}-{s}.jsonl"
            p.write_text("".join(json.dumps({"row_id": r["row_id"], "p": f(chance[r["row_id"]])}) + "\n" for r in rows))
            files.append({"path": str(p), "sha256": sha256_file(p)})
        methods[name] = {"files": files, "calibration": None}
    z = {"dataset": str(ds), "locked": str(ds / "test_LOCKED"), "rows_test_sha256": D.manifest_hash(ds, "rows_test.jsonl"), "methods": methods, "candidate": "T4",
         "p1_reference": "ref", "p2_reference": "B2"}
    path = tmp_path / "TEST_FREEZE.json"
    path.write_text(json.dumps(z))
    return ds, path, tmp_path / "MARK.json"


def test_final_scorer_reads_nothing_without_the_flag_and_only_once(tmp_path, monkeypatch):
    ds, path, mark = frozen(tmp_path)
    opened = []
    real = open

    def spy(file, *a, **k):
        if "LOCKED" in str(file):
            opened.append(mark.exists())
        return real(file, *a, **k)

    monkeypatch.setattr("builtins.open", spy)
    with pytest.raises(SystemExit, match="nothing was read"):
        F.run(path, False, marker=mark, check_git=False)
    with pytest.raises(SystemExit, match="not committed"):
        F.run(path, True, marker=mark)
    assert not opened and not mark.exists()
    out = F.run(path, True, marker=mark, check_git=False)
    assert opened and all(opened)  # the marker stood before the answers were opened
    assert out["P1 training helps"]["holds"] and out["P2 the model adds something"]["holds"] and out["rows"] == 200
    checks = out["planned checks (descriptive)"]
    assert checks["yardstick"]["rows with a market price"] == 200 and checks["P1"]["clusters by calendar week"]["clusters"] > 5
    assert checks["P1"]["clusters by series"]["clusters"] == 1 and out["P1 training helps"]["clusters"] == 100  # one made-up series
    with pytest.raises(SystemExit, match="already taken"):
        F.run(path, True, marker=mark, check_git=False)


def test_final_scorer_refuses_a_changed_forecast_before_it_marks(tmp_path):
    ds, path, mark = frozen(tmp_path)
    with open(tmp_path / "ref-0.jsonl", "a") as f:
        f.write("\n")
    with pytest.raises(SystemExit, match="not the frozen file"):
        F.run(path, True, marker=mark, check_git=False)
    assert not mark.exists()


def test_the_verdict_follows_section_7():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 400).astype(float)
    good, half, c = 0.5 + 0.3 * (2 * y - 1), np.full(400, 0.5), [str(i // 2) for i in range(400)]
    v = F.verdict((good, good, good), half, half, y, c)
    assert v["P1 training helps"]["holds"] and v["P2 the model adds something"]["holds"]
    bad = 0.5 - 0.02 * (2 * y - 1)
    v = F.verdict((good, good, bad), half, good, y, c)  # one seed is worse than the reference: P1 fails, P2 is not tested
    assert not v["P1 training helps"]["holds"] and v["P1 training helps"]["hi"] < 0 and not v["P2 the model adds something"]["tested"]
