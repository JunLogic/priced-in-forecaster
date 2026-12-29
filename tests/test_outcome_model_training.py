"""Track B4 with the tiny random model on the CPU: training, stop and resume, the control, GRPO's settings and reward."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
from implied.outcome_model import data as D, infer as I, models as MO, trainer as T  # noqa: E402
from implied.outcome_model.synthetic import write_dataset  # noqa: E402

HUB = Path(os.environ.get("HF_HOME", r"E:\priced-in-pc\hf-cache")) / "hub"
pytestmark = pytest.mark.skipif(not (HUB / "models--trl-internal-testing--tiny-Qwen2ForCausalLM-2.5").is_dir(),
                                reason="the tiny model is not in the offline cache")


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    f = write_dataset(tmp_path_factory.mktemp("syn"), sizes=(24, 8, 4), long=False)
    rows, tune = D.load_rows(f, "train"), D.load_rows(f, "tune")
    return rows, D.load_labels(f, "train", rows), tune


def cfg(**kw):
    return T.Config(**{**dict(size="tiny", rows_per_step=8, warmup_steps=1, micro_tokens=1500), **kw})


def stop_after(monkeypatch, module, step_file, n):
    """The stop request arrives after n steps, once."""
    monkeypatch.setattr(module, "should_stop", lambda: len(MO.read_jsonl(step_file)) == n)


# ---------------------------------------------------------------- outcome training
@pytest.mark.parametrize("anchor", ["none", "baseline"])
def test_a_stopped_run_ends_like_an_unbroken_one(ds, tmp_path, monkeypatch, anchor):
    rows, labels, tune = ds
    a = {r["row_id"]: 0.3 for r in rows + tune}
    whole = T.train(cfg(anchor=anchor), rows, labels, tmp_path / "whole", anchors=a, device="cpu")
    stop_after(monkeypatch, T, tmp_path / "cut" / "steps.jsonl", 3)
    with pytest.raises(SystemExit) as e:
        T.train(cfg(anchor=anchor), rows, labels, tmp_path / "cut", anchors=a, device="cpu", save_every=2)
    assert e.value.code == 75
    assert [p.name for p in (tmp_path / "cut").glob("ckpt-*")] == ["ckpt-00003"]
    monkeypatch.setattr(T, "should_stop", lambda: False)
    again = T.train(cfg(anchor=anchor), rows, labels, tmp_path / "cut", anchors=a, device="cpu", save_every=2)
    assert again["adapter_sha256"] == whole["adapter_sha256"] and again["head_sha256"] == whole["head_sha256"]
    assert again["steps"] == whole["steps"] == len(MO.read_jsonl(tmp_path / "cut" / "steps.jsonl"))
    assert not list((tmp_path / "cut").glob("ckpt-*"))
    T.predict(tmp_path / "whole", tune, tmp_path / "p1.jsonl", anchors=a, device="cpu")
    T.predict(tmp_path / "cut", tune, tmp_path / "p2.jsonl", anchors=a, device="cpu")
    assert (tmp_path / "p1.jsonl").read_text() == (tmp_path / "p2.jsonl").read_text()
    with pytest.raises(SystemExit, match="another configuration"):  # a checkpoint is not taken over by other settings
        stop_after(monkeypatch, T, tmp_path / "x" / "steps.jsonl", 2)
        try:
            T.train(cfg(anchor=anchor), rows, labels, tmp_path / "x", anchors=a, device="cpu")
        except SystemExit as s:
            assert s.code == 75
        T.train(cfg(anchor=anchor, lr=5e-4), rows, labels, tmp_path / "x", anchors=a, device="cpu")


def test_the_first_answer_is_the_anchor(ds, tmp_path):
    rows, labels, tune = ds
    base = {r["row_id"]: 0.1 + 0.8 * i / len(rows + tune) for i, r in enumerate(rows + tune)}
    for anchor, want in (("baseline", base), ("none", {k: 0.5 for k in base})):
        out = tmp_path / anchor
        T.train(cfg(anchor=anchor, lr=0.0, head_lr=0.0, max_steps=1), rows, labels, out, anchors=base, device="cpu")
        T.predict(out, tune, out / "p.jsonl", anchors=base, device="cpu")
        got = {x["row_id"]: x["p"] for x in MO.read_jsonl(out / "p.jsonl")}
        assert all(got[r["row_id"]] == pytest.approx(want[r["row_id"]], abs=1e-4) for r in tune)


def test_row_weights_reach_the_loss(ds, tmp_path):
    rows, labels, _ = ds
    c = cfg(max_steps=1, lr=0.0, head_lr=0.0, anchor="baseline", rows_per_step=len(rows))
    a = {r["row_id"]: 0.2 for r in rows}
    T.train(c, rows, labels, tmp_path / "w", anchors=a, device="cpu")
    loss = MO.read_jsonl(tmp_path / "w" / "steps.jsonl")[0]["loss"]
    w = np.array([r["weight"] for r in rows])
    y = np.array([labels[r["row_id"]]["outcome"] for r in rows])
    ce = np.where(y == 1, -np.log(0.2), -np.log(0.8))
    # soft_label_loss keeps targets inside [0.001, 0.999]
    ce = 0.999 * ce + 0.001 * np.where(y == 1, -np.log(0.8), -np.log(0.2))
    assert loss == pytest.approx(np.average(ce, weights=w), rel=1e-4)


def test_targets(ds):
    rows, labels, tune = ds
    y = T.targets(cfg(), rows, labels)
    assert all(y[r["row_id"]] == labels[r["row_id"]]["outcome"] for r in rows)
    m = T.targets(cfg(target="mixed"), rows, labels)
    some = [r["row_id"] for r in rows if labels[r["row_id"]]["p7"] is not None]
    assert some and all(m[i] == pytest.approx(0.5 * y[i] + 0.5 * labels[i]["p7"]) for i in some)
    assert all(m[i] == y[i] for i in y if labels[i]["p7"] is None)
    s = T.targets(cfg(target="shuffled"), rows, labels)
    assert s == T.targets(cfg(target="shuffled"), rows, labels) and s != y
    by = {}
    for r in rows:
        by.setdefault(r["event_id"], set()).add(s[r["row_id"]])
    assert all(len(v) == 1 for v in by.values())  # an event still has one answer: another event's
    assert sum(next(iter(v)) for v in by.values()) == sum({r["event_id"]: y[r["row_id"]] for r in rows}.values())
    with pytest.raises(D.DataError, match="only training rows"):
        T.targets(cfg(), tune, labels)


def test_every_row_is_used_once_per_epoch():
    o = T.order_of(10, 2, seed=1)
    assert sorted(o[:10]) == sorted(o[10:]) == list(range(10)) and o[:10] != o[10:]
    assert o == T.order_of(10, 2, seed=1) != T.order_of(10, 2, seed=2)


def test_slow_steps_stop_only_after_five_in_a_row():
    s = T.SlowSteps()
    assert not any(s.add(1.0, 100) for _ in range(30))
    assert not any(s.add(4.0, 100) for _ in range(4)) and not s.add(1.0, 100)
    assert [s.add(4.0, 100) for _ in range(5)] == [False] * 4 + [True]


def test_a_loss_that_is_not_a_number_ends_the_run(ds, tmp_path, monkeypatch):
    import implied.distill.losses as LO
    rows, labels, _ = ds
    monkeypatch.setattr(LO, "soft_label_loss", lambda z, y: z.sum() * float("nan"))
    with pytest.raises(T.SelfStop, match="nan"):
        T.train(cfg(), rows, labels, tmp_path / "nan", device="cpu")


# ---------------------------------------------------------------- untrained forecasts
def test_untrained_forecasts_go_on_after_a_stop(ds, tmp_path, monkeypatch):
    _, _, tune = ds
    lm, tok = MO.load("tiny", "cpu")
    I.direct(lm, tok, tune, tmp_path / "d.jsonl", device="cpu", budget=1500)
    p = I.collect(tmp_path / "d.jsonl", tune)
    assert set(p) == {r["row_id"] for r in tune} and all(0 < v < 1 for v in p.values())
    s = {"max_new_tokens": 8}
    I.reasoned(lm, tok, tune, tmp_path / "r1.jsonl", device="cpu", budget=6000, sampling=s)
    monkeypatch.setattr(I, "should_stop", lambda: len(MO.read_jsonl(tmp_path / "r2.jsonl")) > 0)
    with pytest.raises(SystemExit) as e:
        I.reasoned(lm, tok, tune, tmp_path / "r2.jsonl", device="cpu", budget=6000, sampling=s)
    assert e.value.code == 75
    monkeypatch.setattr(I, "should_stop", lambda: False)
    I.reasoned(lm, tok, tune, tmp_path / "r2.jsonl", device="cpu", budget=6000, sampling=s)
    assert (tmp_path / "r1.jsonl").read_text() == (tmp_path / "r2.jsonl").read_text()
    from implied.outcome_model.baselines import topic_rate
    q = I.collect(tmp_path / "r1.jsonl", tune)  # a random model writes nothing readable: every row gets its starting rate
    assert all(q[r["row_id"]] == topic_rate(r) for r in tune)


# ---------------------------------------------------------------- GRPO
def test_reward_is_the_plans():
    from implied.outcome_model.grpo import reward
    assert reward("so. Probability: 0.7", 1) == pytest.approx(1 - 0.09 + 0.5)
    assert reward("so. Probability: 0.7", 0) == pytest.approx(1 - 0.49 + 0.5)
    assert reward("perhaps 0.7", 1) == -1


def test_stop_signs():
    from implied.outcome_model.grpo import collapse_reason
    rng = np.random.default_rng(0)
    ok = [{"row_id": i // 4, "p": float(x)} for i, x in enumerate(rng.uniform(0.1, 0.9, 200))]
    assert collapse_reason(ok) is None
    assert "readable" in collapse_reason([dict(a, p=None if i % 4 == 0 else a["p"]) for i, a in enumerate(ok)])
    assert "0.02" in collapse_reason([dict(a, p=0.0 if i % 5 else 0.5) for i, a in enumerate(ok)])
    assert "differ" in collapse_reason([dict(a, p=0.4) for a in ok])


def test_grpo_setting_reaches_trl_and_a_stopped_run_ends_like_an_unbroken_one(ds, tmp_path, monkeypatch):
    pytest.importorskip("trl")
    from implied.outcome_model import grpo as G
    rows, labels, _ = ds
    c = G.Config(size="tiny", max_new_tokens=8, max_questions=16)
    use = G.pick_rows(c, rows)
    assert len(use) == 16 and len({r["event_id"] for r in use}) == 16
    monkeypatch.setattr(G, "encode", lambda *a, **k: [])
    # a random model writes no probability: give the answers different rewards, so that there is something to learn from
    monkeypatch.setattr(G, "reward", lambda t, y: float(len(t) % 7) / 7)
    monkeypatch.setattr(G, "collapse_reason", lambda a: None)
    trainer, _ = G.make_trainer(c, use, labels, tmp_path / "t", device="cpu")
    assert trainer.args.scale_rewards == "none" and trainer.scale_rewards == "none" and trainer.beta == 0.0 and trainer.ref_model is None
    assert trainer.args.num_generations == 4 and trainer.args.steps_per_generation == 4 and trainer.generation_config.top_p == 1.0
    assert trainer.args.lr_scheduler_type == "cosine" and trainer.args.get_warmup_steps(100) == 10
    # and it does what it says: the advantage is reward minus the question's mean, not divided by anything
    seen = {}
    real = trainer._generate_and_score_completions

    def spy(batch):
        out = real(batch)
        seen["adv"] = out["advantages"].tolist()
        return out

    monkeypatch.setattr(trainer, "_generate_and_score_completions", spy)
    trainer.args.max_steps = 1
    trainer.train()
    r = np.array([a["reward"] for a in MO.read_jsonl(tmp_path / "t" / "answers.jsonl")][:16]).reshape(4, 4)
    assert np.allclose(sorted(seen["adv"]), sorted((r - r.mean(1, keepdims=True)).ravel()), atol=1e-6) and r.std() > 0

    whole = G.train(c, rows, labels, tmp_path / "whole", device="cpu")
    monkeypatch.setattr(G, "should_stop", lambda: len(MO.read_jsonl(tmp_path / "cut" / "steps.jsonl")) == 2)
    with pytest.raises(SystemExit) as e:
        G.train(c, rows, labels, tmp_path / "cut", device="cpu")
    assert e.value.code == 75
    monkeypatch.setattr(G, "should_stop", lambda: False)
    again = G.train(c, rows, labels, tmp_path / "cut", device="cpu")
    assert whole["steps"] == again["steps"] == 4
    assert (tmp_path / "whole" / "answers.jsonl").read_text() == (tmp_path / "cut" / "answers.jsonl").read_text()
    assert whole["adapter_sha256"] == again["adapter_sha256"]
