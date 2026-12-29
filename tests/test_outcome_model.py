"""Track B4 without a model: guards of the loader, baselines, scores, the ledger of looks. Made-up data only."""

import json

import numpy as np
import pytest

pytest.importorskip("sklearn")
from implied.outcome_model import baselines as B, calibrate as C, data as D, looks as L, messages as M, scoring as S  # noqa: E402
from implied.outcome_model.synthetic import write_dataset  # noqa: E402


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    return write_dataset(tmp_path_factory.mktemp("syn"), sizes=(120, 60, 20), long=False)


def rewrite(folder, name, rows):
    """Change a file and its hash in the manifest, as a wrong build would."""
    import hashlib
    text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()
    (folder / name).write_bytes(text)
    m = json.loads((folder / "manifest.json").read_text())
    m["files_sha256"][name] = hashlib.sha256(text).hexdigest()
    (folder / "manifest.json").write_text(json.dumps(m))


# ---------------------------------------------------------------- loader
def test_loader_reads_and_checks_hashes(tmp_path):
    f = write_dataset(tmp_path, sizes=(20, 20, 20), long=False)
    rows = D.load_rows(f, "train")
    assert len({r["event_id"] for r in rows}) == 20 and set(D.load_labels(f, "train", rows)) == {r["row_id"] for r in rows}
    with open(f / "rows_train.jsonl", "a", encoding="utf-8") as h:
        h.write("\n")
    with pytest.raises(D.DataError, match="not the file the manifest"):
        D.load_rows(f, "train")


@pytest.mark.parametrize("change,why", [
    (lambda r: r.update(outcome=1), "give the answer away"),
    (lambda r: r["features"].update(own_price=0.4), "give the answer away"),
    (lambda r: r.update(as_of="2026-07-01"), "outside train"),
    (lambda r: r.update(split="tune"), "belongs to tune"),
    (lambda r: r.update(weight=0.9), "weights are not"),
    (lambda r: r.pop("prompt_nonews"), "missing"),
])
def test_loader_refuses_bad_rows(tmp_path, change, why):
    f = write_dataset(tmp_path, sizes=(20, 5, 5), long=False)
    rows = [json.loads(x) for x in (f / "rows_train.jsonl").read_text().splitlines()]
    change(rows[0])
    rewrite(f, "rows_train.jsonl", rows)
    with pytest.raises(D.DataError, match=why):
        D.load_rows(f, "train")


def test_excluded_event_is_refused(tmp_path):
    from implied.forecaster.exclusions import ExcludedEventError, load_exclusions
    f = write_dataset(tmp_path, sizes=(20, 5, 5), long=False)
    rows = [json.loads(x) for x in (f / "rows_train.jsonl").read_text().splitlines()]
    e = sorted(load_exclusions().kalshi_events)[0]
    old = rows[0]["event_id"]
    for r in rows:
        if r["event_id"] == old:
            r["event_id"] = e
    rewrite(f, "rows_train.jsonl", rows)
    with pytest.raises(ExcludedEventError):
        D.load_rows(f, "train")


def test_the_test_answers_cannot_be_read(ds):
    rows = D.load_test_rows(ds)
    with pytest.raises(D.DataError):
        D.load_labels(ds, "test", rows)
    with pytest.raises(D.DataError):
        D.load_rows(ds, "test")
    with pytest.raises(D.DataError, match="final scorer only"):
        D._read_jsonl(ds / "test_LOCKED" / "labels_test.jsonl")


def test_folds_keep_clusters_whole_and_are_fixed(ds):
    rows = D.load_rows(ds, "train")
    f = D.cluster_folds(rows)
    assert f == D.cluster_folds(list(reversed(rows))) and set(f.values()) == set(range(5))


# ---------------------------------------------------------------- answers
@pytest.mark.parametrize("text,p", [("Because. Probability: 0.37", 0.37), ("Probability: 0.2 ... Probability: 0.9", 0.9),
                                    ("**Probability: 0.05**", 0.05), ("Probability: 1", 1.0), ("Probability: 37%", None),
                                    ("Probability: 37", None), ("I would say 0.4", None), ("Probability: 1.5", None), ("", None)])
def test_parse(text, p):
    assert M.parse_probability(text) == p


def test_a_favourite_number_is_noticed():
    from implied.outcome_model.infer import most_common_share
    assert most_common_share([0.37] * 4 + [None, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]) == {"value": 0.37, "share": 0.4, "answers": 10, "warning": True}
    assert not most_common_share([i / 10 for i in range(1, 10)])["warning"] and most_common_share([None])["warning"]


def test_messages_are_the_frozen_ones():
    plan = " ".join((D.Path(__file__).resolve().parents[1] / "docs/model/TRAINING_PLAN.md").read_text(encoding="utf-8").split())
    assert M.DIRECT in plan
    first, last = M.REASONED.split(" Then write")
    assert first.split("events. ")[1] in plan and "Then write" + last in plan  # the last sentence is amendment 4's
    assert first.split("Reason in")[0] == M.DIRECT.split("Will it resolve")[0] and "0.37" not in M.REASONED


# ---------------------------------------------------------------- scores
def test_scores_by_hand():
    assert S.brier([0.7, 0.7], [1, 0]) == pytest.approx((0.09 + 0.49) / 2)
    assert S.brier([0.0], [1]) == pytest.approx(0.99 ** 2)  # clipped to 0.01
    assert S.auc([0.1, 0.4, 0.4, 0.8], [0, 0, 1, 1]) == pytest.approx(3.5 / 4)
    assert S.ece([0.25, 0.25, 0.85], [0, 1, 1]) == pytest.approx(2 / 3 * 0.25 + 1 / 3 * 0.15)
    assert S.log_score([0.5], [1]) == pytest.approx(np.log(2))


def test_interval_is_the_plans_formula():
    d, c = [0.1, -0.2, 0.05, -0.1, 0.02], ["b", "a", "b", "c", "a"]
    got = S.paired_interval(d, c, n_boot=500)
    rng, names = np.random.default_rng(20261223), ["a", "b", "c"]
    slow = []
    for pick in rng.integers(0, 3, size=(500, 3)):  # written out: draw clusters, pool their rows, take the mean
        pool = [x for i in pick for x, k in zip(d, c) if k == names[i]]
        slow.append(sum(pool) / len(pool))
    assert (got["lo"], got["hi"]) == pytest.approx(tuple(np.percentile(slow, [2.5, 97.5]))) and got["diff"] == pytest.approx(np.mean(d))
    assert S.BOOT_SEED == 20261223 and S.N_BOOT == 10_000


def test_platt_repairs_a_forecast_that_is_too_sure():
    rng = np.random.default_rng(0)
    q = rng.uniform(0.1, 0.9, 4000)
    y = (rng.random(4000) < q).astype(int)
    loud = S.sigmoid(3 * S.logit(q))
    fit = C.fit([loud], y)
    assert fit["coef"][0] == pytest.approx(1 / 3, abs=0.05)
    assert S.brier(C.apply(fit, [loud]), y) < S.brier(loud, y)


# ---------------------------------------------------------------- baselines
def test_out_of_fold_never_sees_its_own_cluster(ds, monkeypatch):
    rows = D.load_rows(ds, "train")
    y = {k: v["outcome"] for k, v in D.load_labels(ds, "train", rows).items()}
    pairs = []
    real_fit, real_predict = B._Model.fit, B._Model.predict

    def fit(self, rs, *a):
        self.seen = {r["cluster_id"] for r in rs}
        return real_fit(self, rs, *a)

    def predict(self, rs):
        pairs.append(self.seen & {r["cluster_id"] for r in rs})
        return real_predict(self, rs)

    monkeypatch.setattr(B._Model, "fit", fit)
    monkeypatch.setattr(B._Model, "predict", predict)
    p = B.out_of_fold("B2", rows, y)
    assert len(pairs) == 5 * (3 * 5 + 1) and not any(pairs)
    # flipping one cluster's answers leaves its own forecasts unchanged
    c = rows[0]["cluster_id"]
    q = B.out_of_fold("B2", rows, {r["row_id"]: 1 - y[r["row_id"]] if r["cluster_id"] == c else y[r["row_id"]] for r in rows})
    mine = np.array([r["cluster_id"] == c for r in rows])
    assert np.allclose(p[mine], q[mine]) and not np.allclose(p[~mine], q[~mine])


def test_baselines_find_the_signal(ds):
    rows, new = D.load_rows(ds, "train"), D.load_rows(ds, "tune")
    y = {k: v["outcome"] for k, v in D.load_labels(ds, "train", rows).items()}
    yn = [D.load_labels(ds, "tune", new)[r["row_id"]]["outcome"] for r in new]
    out = B.run_all(rows, y, new)
    assert set(out) == set(B.NAMES)
    for name, x in out.items():
        assert len(x["train"]) == len(rows) and len(x["new"]) == len(new)
        assert S.auc(x["new"], yn) > 0.65, name


# ---------------------------------------------------------------- looks
def test_ledger_counts_stops_at_30_and_is_free_for_the_same_file(ds, tmp_path):
    rows = D.load_rows(ds, "tune")
    led = tmp_path / "looks.jsonl"
    p = {r["row_id"]: 0.3 for r in rows}
    p[rows[0]["row_id"]] = 0.31
    a = L.look(ds, rows, p, "X", 1, ledger=led)
    assert a["look"] == 1 and a["official"]["n"] == 60 and "TUNING" in a["data"]
    assert L.look(ds, rows, p, "X", 1, ledger=led) == a and len(L.read(led)) == 1
    for i in range(2, 31):
        L.look(ds, rows, {k: v + i / 1000 for k, v in p.items()}, "X", 1, ledger=led)
    with pytest.raises(L.LooksExhausted):
        L.look(ds, rows, {k: 0.9 for k in p}, "X", 1, ledger=led)
    assert len(L.read(led)) == 30 and not led.with_suffix(".lock").exists()
    with pytest.raises(ValueError, match="no forecast"):
        L.look(ds, rows, {}, "Y", 1, ledger=led)
