"""Prompt 42: the context cross-check and the TRAIN-only description. Synthetic rows only: no database, no truth."""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("_train_describe", ROOT / "scripts" / "teacher" / "train_describe.py")
td = importlib.util.module_from_spec(spec)
spec.loader.exec_module(td)

from implied.confirm import frozen  # noqa: E402

B = {"ladder": 0.4, "isolated": 0.3}


def row(i, split="train"):
    return {"split": split, "event": f"E{i // 2}", "stratum": "ladder" if i % 2 else "isolated",
            "question": f"Q{i}?", "as_of_date": "2026-01-10",
            "clues": [{"id": "a", "question": "weak clue", "price": 0.2, "strength": 0.1},
                      {"id": "b", "question": "strong clue", "price": 0.7, "strength": 0.9}]}


def test_non_train_ids_are_refused():
    ids = {"a", "b"}
    td.check_train_ids({"a": row(0)}, ids, set())
    for rows, tune in (({"a": row(0, "tune")}, set()), ({"c": row(0)}, set()), ({"a": row(0)}, {"a"})):
        with pytest.raises(ValueError):
            td.check_train_ids(rows, ids, tune)


def test_compare_counts_clue_changes_and_reordering():
    mine = {"a": row(0), "b": row(1)}
    other = {"a": row(0), "b": dict(row(1), clues=row(1)["clues"][::-1])}
    got = td.compare_split(mine, other, B)["differences"]
    assert got["clue_list"]["n"] == 1 and got["prompt_HP"]["n"] == 1 and got["prompt_HP0"]["n"] == 0
    data = {t: {"prompt": frozen.task_message("HP", r, B[r["stratum"]]), "b": B[r["stratum"]]}
            for t, r in other.items()}
    assert td.compare_prompts(mine, data, B)["kinds"] == {"identical": 1, "clue_order_or_whitespace_only": 1}


def test_analyse_signs_and_calibration():
    rows = {f"t{i}": row(i) for i in range(20)}
    truth = {t: 0.9 for t in rows}
    d = td.analyse(rows, {"HP": {t: 0.9 for t in rows}, "HP0": {t: 0.5 for t in rows}}, B, truth)
    g = d["groups"]["all"]
    assert g["tasks"] == 20 and g["events"] == 10
    assert g["kl"]["mean"]["HP"] == pytest.approx(0.0)
    assert g["brier"]["HP_minus_HP0"]["mean"] == pytest.approx(-0.16)
    assert g["kl"]["HP_minus_HP0"]["hi"] < 0
    assert d["calibration_all"]["HP"][9] == {"bin": "0.9-1.0", "n": 20, "mean_p": pytest.approx(0.9),
                                             "mean_realised": pytest.approx(0.9)}
    assert "descriptive only" in td.markdown(d)
