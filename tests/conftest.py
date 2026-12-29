import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "data" / "fixtures"
PLANS = ROOT / "examples" / "plans"


@pytest.fixture
def fixture_json():
    def load(name):
        return json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    return load


@pytest.fixture
def plan_json():
    def load(name):
        return json.loads((PLANS / name).read_text(encoding="utf-8"))
    return load


@pytest.fixture
def demo():
    from implied.data import demo_store
    return demo_store()


# ------------------------------------------------------------------ synthetic TUNE eval case (Prompt 52)
@pytest.fixture
def tune_case(tmp_path, monkeypatch):
    """Factory for a synthetic TUNE eval case as the three train.py subcommands see it: TRAIN/TUNE rows, a dataset
    file, TUNE contexts (with the D-74 pins pointed at them), K = 3 fold runs with OOF files, TUNE predictions and a
    format-2 freeze. Torch-free. No truth is written until ``f.read_truth()`` / ``f.evaluate()`` run the logged look."""
    import hashlib
    import types

    import numpy as np

    def make(n_tune=30, ctx_fn=None, v12=True, freeze=True, sub="case", strata=False):
        from implied.distill import config as CF, d74, tunetruth as TT
        from implied.distill.manifest import sha256_file

        d = tmp_path / sub
        d.mkdir()
        rng = np.random.default_rng(0)
        train = [{"task_id": f"tr{i:02d}", "event_id": f"e{i % 7}", "b": 0.4, "split": "train",
                  "target_source": "realised_t7", "target_p": float(rng.uniform(.05, .95))} for i in range(42)]
        tune = [{"task_id": f"tu{i:02d}", "event_id": f"f{i % 9}", "b": 0.4, "split": "tune",
                 **({"v12_p": 0.45} if v12 else {}),
                 **({"stratum": ("hidden-event", "isolated", "ladder", "siblings")[i % 4]} if strata else {})}
                for i in range(n_tune)]
        ctx_fn = ctx_fn or (lambda i, t: {"target_id": f"kalshi:KXIPO-26-{i}", "as_of": 1_790_000_000,
                                          "event": f"KXIPO-26-{i}", "clues": []})
        ctx = {r["task_id"]: dict(ctx_fn(i, r["task_id"]), task_id=r["task_id"]) for i, r in enumerate(tune)}
        f = types.SimpleNamespace(train=train, tune=tune, ctx=ctx, dir=d)
        f.contexts = d / "contexts_tune.json"
        f.contexts.write_text(json.dumps({"split": "tune", "window": list(TT.TUNE_WINDOW), "rows": ctx}), encoding="utf-8")
        f.data = d / "dataset.jsonl"
        f.data.write_text("".join(json.dumps(r) + "\n" for r in train + tune), encoding="utf-8")
        # D-74 pins -> this synthetic contexts file and a committed-style list computed by the frozen rule
        f.excluded_file = d / "d74_excluded_tune.json"
        f.excluded_file.write_text(json.dumps({"rule": "implied.distill.d74", "contexts_tune_sha256":
                                               sha256_file(f.contexts).upper(),
                                               "excluded": d74.excluded_tasks(ctx)}, indent=1), encoding="utf-8")
        monkeypatch.setattr(d74, "CONTEXTS_TUNE_SHA256", sha256_file(f.contexts))
        monkeypatch.setattr(d74, "EXCLUDED_FILE", f.excluded_file)
        monkeypatch.setattr(d74, "EXCLUDED_SHA256", d74.sha256_lf(f.excluded_file))
        # fold runs
        base = dict(model_path="m", data="x.jsonl", out="o", target_mode="soft", target_source="realised_t7", seed=0,
                    lora_r=16, lr=1e-4, head_lr=1e-3, epochs=2, max_steps=0, micro_batch=1, grad_accum=16,
                    max_prompt_tokens=4096, skip_overlong=False, save_every=50, warmup_steps=10, fold=-1, folds=0,
                    fold_seed=0, device="auto", quant4=False, limit_rows=0, grad_checkpointing=True)
        (d / "main").mkdir()
        f.manifest = d / "main" / "run_manifest.json"
        f.manifest.write_text(json.dumps({"config": base, "data_sha256": "d" * 64, "adapter_sha256": "a" * 64,
                                          "head_sha256": "h" * 64}))
        f.oof = []
        for k in range(3):
            cfg = dict(base, fold=k, folds=3, fold_seed=0, out=f"o{k}")
            run = d / f"oof{k}"
            run.mkdir()
            (run / "run_manifest.json").write_text(json.dumps({"config": cfg, "data_sha256": "d" * 64,
                                                               "adapter_sha256": str(k)}))
            c = CF.TrainConfig(**{kk: v for kk, v in cfg.items() if kk in CF.TrainConfig.__dataclass_fields__})
            _, held = CF.select_rows(c, train)
            p = run / f"oof_fold{k}.jsonl"
            p.write_text("".join(json.dumps({"task_id": r["task_id"], "p": 0.5, "fallback": False}) + "\n"
                                 for r in held))
            f.oof.append(p)
        f.pred = d / "tune_pred.jsonl"
        f.pred.write_text("".join(json.dumps({"task_id": r["task_id"], "p": 0.6, "fallback": False}) + "\n"
                                  for r in tune))
        f.freeze = d / "freeze.json"
        f.inputs = dict(data_path=f.data, tune_data_path=f.data, contexts_path=f.contexts)
        if freeze:
            TT.freeze_inputs(f.manifest, f.pred, f.oof, train, tune, f.freeze, ctx_rows=ctx, **f.inputs)
        f.truth, f.record = d / "tune_truth.json", d / "tune_truth_record.json"
        f.report, f.log = d / "tune_report.json", d / "tune_looks.log"
        f.truth_values = {r["task_id"]: float(rng.uniform(.05, .95)) for r in tune}
        f.sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()

        def read_truth(*, truth=None, record=None, freeze=None, pred=None, oof=None, log=None, db_sha=TT.KALSHI_DB_SHA256,
                       db_after=None, fail=None):
            """The real ``record_tune_truth`` (checks, log, truth file, record) with only the kalshi.db reader replaced
            by the synthetic values; ``fail``: the reader raises it."""
            def reader(*_a, audit=None, **_k):
                if fail is not None:
                    raise fail
                audit.update(kalshi_db_sha256_before=db_sha, kalshi_db_sha256_after=db_after or db_sha)
                return dict(f.truth_values)

            with monkeypatch.context() as m:
                m.setattr(TT, "read_tune_truth", reader)
                return TT.record_tune_truth(
                    f.ctx, {"split": "tune", "window": list(TT.TUNE_WINDOW)}, f.tune, "synthetic.db",
                    freeze_path=freeze or f.freeze, contexts_path=f.contexts, tune_data_path=f.data, data_path=f.data,
                    truth_path=truth or f.truth, record_path=record or f.record, log_path=log or f.log,
                    tune_pred_path=pred or f.pred, oof_paths=oof or f.oof, world=None if db_sha else "synthetic")

        def evaluate(**over):
            kw = dict(freeze_path=f.freeze, tune_pred_path=f.pred, oof_paths=f.oof, truth_path=f.truth,
                      record_path=f.record, contexts_path=f.contexts, tune_data_path=f.data, data_path=f.data,
                      report_path=f.report, log_path=f.log)
            return TT.evaluate_logged(f.train, f.tune, f.ctx, **dict(kw, **over))

        f.read_truth, f.evaluate = read_truth, evaluate
        return f

    return make


def pytest_collection_modifyitems(config, items):
    """Skip the tests listed in needs_private_data.txt: their input files are not published."""
    listed = (Path(__file__).parent / "needs_private_data.txt").read_text(encoding="utf-8")
    ids = {line for line in listed.splitlines() if line and not line.startswith("#")}
    skip = pytest.mark.skip(reason="needs data that is not in the public copy")
    for item in items:
        if item.nodeid.split("[")[0] in ids:
            item.add_marker(skip)
