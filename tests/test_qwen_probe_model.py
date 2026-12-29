"""The Qwen probe readout on the tiny random Qwen2 in the offline hf-cache (CPU only): determinism, batch invariance,
base vs adapter, and the script's guards. No real model, no GPU, no outcome."""

import importlib.util
import json
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("transformers")

from implied.distill import build, data as D, trainer as TR  # noqa: E402
from implied.qwen_test import probe as P  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HUB = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME", r"E:\priced-in-pc\hf-cache")) / "hub")


def snapshot(name):
    snaps = sorted((HUB / f"models--{name.replace('/', '--')}" / "snapshots").glob("*"))
    return str(snaps[-1]) if snaps else None


TINY = snapshot("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5")
pytestmark = pytest.mark.skipif(TINY is None, reason="tiny model not in the offline hf-cache")


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"qwen_{name}", ROOT / "scripts" / "qwen_test" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def tiny():
    lm, tok = TR.load_model(TINY, "cpu")
    lm.eval()
    return lm, tok


MSGS = [P.item_message(f"Will event {i} happen before the deadline, with a longer title {'x' * i}?", "2026-10-31")
        for i in range(7)]


def test_readout_is_deterministic_and_batch_invariant(tiny):
    lm, tok = tiny
    a = P.p_yes(lm, tok, MSGS, 1, "cpu")
    b = P.p_yes(lm, tok, MSGS, 4, "cpu")
    c = P.p_yes(lm, tok, MSGS, 4, "cpu")
    assert b == c and all(0 < x < 1 for x in a)
    assert a == pytest.approx(b, abs=1e-5)
    assert len(set(round(x, 8) for x in a)) > 1


def test_readout_matches_full_logits(tiny):
    lm, tok = tiny
    yes, no = P.readout_ids(tok)
    ids = tok(P.render(tok, MSGS[2]), add_special_tokens=False, return_tensors="pt")["input_ids"]
    with torch.no_grad():
        logits = lm(input_ids=ids).logits[0, -1].float()
    want = torch.softmax(torch.stack([logits[yes], logits[no]]), 0)[0].item()
    assert P.p_yes(lm, tok, [MSGS[2]], 1, "cpu")[0] == pytest.approx(want, abs=1e-5)


def test_render_ends_at_the_assistant_turn(tiny):
    _, tok = tiny
    text = P.render(tok, MSGS[0])
    assert P.SYSTEM in text and text.rstrip().endswith("assistant")


@pytest.fixture(scope="module")
def adapter(tmp_path_factory):
    tr, tu, truth = load_script_build().synthetic(n_train=12, n_tune=4)
    B = {"ladder": 0.25, "siblings": 0.25, "isolated": 0.16, "hidden-event": 0.25}
    rows = build.build_dataset(tr, tu, B, truth_fn=lambda rs: {t: truth[t] for t in rs})
    tmp = tmp_path_factory.mktemp("adapter")
    D.write_rows(rows, tmp / "data.jsonl")
    cfg = TR.TrainConfig(model_path=TINY, data=str(tmp / "data.jsonl"), out=str(tmp / "out"), device="cpu",
                         max_steps=2, grad_accum=2, warmup_steps=1, save_every=2, max_prompt_tokens=2048, epochs=1.0,
                         lr=5e-2)
    TR.train(cfg, log=lambda *_: None)
    return tmp / "out" / "final"


def load_script_build():
    spec = importlib.util.spec_from_file_location("distill_build_script", ROOT / "scripts" / "distill" / "build_dataset.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Args:
    def __init__(self, **kw):
        self.base, self.adapter, self.model, self.quant4, self.batch_size, self.label = False, None, None, False, 4, None
        self.__dict__.update(kw)


def fake_sets_file(tmp_path):
    body = {"sets": {n: [{"id": f"kalshi:{n[:3].upper()}-{i}", "event": f"EV{n[:3]}{i}", "question": f"Q {i}?",
                          "deadline": "2026-10-01"} for i in range(6)] for n in P.ORDER}}
    path = tmp_path / "sets.json"
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


def test_script_runs_base_and_adapter_and_compares(tmp_path, adapter, monkeypatch):
    mod = load_script("probe_qwen")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    sets_file = fake_sets_file(tmp_path)
    runs, results = tmp_path / "runs", tmp_path / "results"
    label, m = mod.run(Args(base=True, model=TINY), sets_file=sets_file, runs=runs, expected_sha=None)
    assert label == "base" and m["adapter_sha256"] is None and m["model_weights_sha256"]
    label2, m2 = mod.run(Args(adapter=str(adapter)), sets_file=sets_file, runs=runs, expected_sha=None)
    assert label2 == f"adapter_{m2['adapter_sha256'][:12]}" and m2["model_path"] == TINY
    _, base_rows = P.read_run(runs / "base")
    _, ad_rows = P.read_run(runs / label2)
    assert [r["id"] for r in base_rows] == [r["id"] for r in ad_rows]
    assert [r["p"] for r in base_rows] != [r["p"] for r in ad_rows]  # the adapter changed the readout
    outcome = lambda i: int(i.endswith(("1", "3", "5")))  # noqa: E731
    res = mod.score(label2, runs=runs, results=results, outcome_of=outcome, dbs=False)
    assert set(res["vs_base"]) >= {"post_cutoff", "positive_control"}
    assert (results / f"probe_{label2}.json").exists()


def test_script_refuses_without_explicit_device(tmp_path, monkeypatch):
    mod = load_script("probe_qwen")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    loaded = []
    with pytest.raises(P.ProbeRefused):
        mod.run(Args(base=True, model=TINY), sets_file=fake_sets_file(tmp_path), runs=tmp_path / "r",
                expected_sha=None, loader=lambda a: loaded.append(a))
    assert loaded == []
    assert mod.main(["--base", "--model", TINY, "--no-score"]) == 2


def test_forecast_predictor_checks_every_prompt_length_first(adapter):
    mod = load_script("forecast_cohort")
    man = P.find_manifest(adapter)
    rows = [{"task_id": "t1", "prompt": "short", "b": 0.3}, {"task_id": "t2", "prompt": "word " * 3000, "b": 0.3}]
    with pytest.raises(mod.C.CohortRefused, match="1 prompts exceed"):
        mod.default_predict(adapter, man)(rows)
    out = mod.default_predict(adapter, man)(rows[:1])
    assert out[0]["task_id"] == "t1" and 0 < out[0]["p"] < 1
