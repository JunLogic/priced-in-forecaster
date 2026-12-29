"""Unit tests for the data-audit helpers (synthetic rows; no db, no world). Run: .venv/Scripts/python -m pytest scripts/audit"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from audit_common import V12_BASE, V12_LAMBDA, kl_vec, shrink  # noqa: E402
from cand_matrix import Table, full_candidates, menu_raw  # noqa: E402


def row(stratum="siblings", y=0.3, p_m1=0.6, p_m0=0.55):
    return {"task_id": "t", "event": "e", "stratum": stratum, "y": y, "p_m1": p_m1, "p_m0": p_m0,
            "ctx": [{"id": "a", "p": 0.55, "sim": 0.9, "same_event": True, "d7": None, "close_gap_d": 1, "same_template": True},
                    {"id": "b", "p": 0.30, "sim": 0.5, "same_event": True, "d7": None, "close_gap_d": 1, "same_template": False},
                    {"id": "c", "p": 0.10, "sim": 0.2, "same_event": False, "d7": None, "close_gap_d": 1, "same_template": False}],
            "spec_cands": {"partition:complete": 0.4, "ladder:all:damped": 0.5}}


def test_v12_is_shrunk_v11():
    T = Table([row()])
    assert np.isclose(T.p_v12[0], shrink(np.array([0.6]), ["siblings"], V12_LAMBDA, V12_BASE)[0])
    assert np.isclose(T.kl["v1.2"][0], kl_vec(0.3, T.p_v12[0]))


def test_oracle_is_never_worse_than_v12_and_is_ordered_by_candidate_set():
    T = Table([row(), row("ladder", 0.8, 0.7, 0.6), row("isolated", 0.05, 0.9, 0.9)])
    best = {k: T.oracle(k)[0] for k in ("all", "structured", "menu")}
    for k in best:
        assert (best[k] <= T.kl["v1.2"] + 1e-12).all()  # v1.1|s (= v1.2) is in every set
    assert (best["all"] <= best["structured"] + 1e-12).all()  # 'all' is a superset of 'structured'


def test_oracle_picks_the_exact_copy_when_it_exists():
    r = row(y=0.30)
    T = Table([r])
    kl, name, n = T.oracle("all")
    assert name[0].startswith("copy:b") and kl[0] < 1e-9 and n[0] > 10


def test_menu_is_rank_based():
    m = menu_raw(row())
    assert m["rank1"] == 0.55 and m["rank2"] == 0.30 and m["rank3"] == 0.10 and m["se_top"] == 0.55 and m["sib_maxp"] == 0.55
    assert "copy:a" in full_candidates(row())
