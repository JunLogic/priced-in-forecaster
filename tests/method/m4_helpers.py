"""Synthetic records and targets shared by the M4 tests (scoring, H1, ablation)."""

import json
from pathlib import Path

import pytest

from implied.method import scoring
from implied.method.arithmetic import expit, logit
from implied.method.schema import record_from_dict
from implied.method.version import METHOD_VERSION

FIX = Path(__file__).parent / "fixtures"
AS_OF = "2026-12-11T18:43:58Z"
DUE = "2026-12-18T18:43:58Z"


@pytest.fixture(autouse=True)
def loose_targets(monkeypatch):
    """The synthetic targets of these tests are not whole banks; ``test_scoring_bank.py`` tests the real check."""
    monkeypatch.setattr(scoring, "check_banks", lambda paths: [])


def rec(task_id, q, mode="hidden_price", p0=0.2, runner="frontier-sonnet", model="sonnet", ticker=None, as_of=AS_OF):
    """A schema-valid record whose single evidence item moves p0 to q."""
    d = json.loads((FIX / "fx01_forecast_base_rate.json").read_text(encoding="utf-8"))
    llr = logit(q) - logit(p0)
    d.update(record_id=f"{task_id}|{runner}", mode=mode, as_of=as_of, q=q, decomposition=None, coherence=[], change_log=[],
             chain={})
    d["question"].update(question_id="kalshi:" + (ticker or task_id), market_ticker=ticker, event_ticker=None, family_id=None,
                         family_relation=None)
    d["base_rate"]["p0"] = p0
    d["evidence"] = [{"id": "e1", "claim": "c", "source_url": "https://a.example.org/x", "published_at": "2026-12-01",
                      "direction": "up" if llr > 0 else "down", "log_lr": llr}]
    d["updates"] = {"prior_source": "base_rate", "prior": p0, "logit_prior": logit(p0), "sum_log_lr": llr,
                    "logit_q_raw": logit(p0) + llr, "q_raw": expit(logit(p0) + llr)}
    d["calibration"] = {"method": "identity", "params": {}, "q": q}
    d["log"] = {"runner_id": runner, "model": model, "method_version": METHOD_VERSION}
    return record_from_dict(d)


def tgt(task_id, price, event, mode="hidden_price", stratum="liquid", anchor=None, outcome=None, t7=None, bank="B1"):
    specs = ([{"kind": "price_t_plus_7", "value": t7, "due_utc": DUE}, {"kind": "outcome", "value": outcome, "due_utc": None}]
             if mode == "forecast" else [{"kind": "price_at_as_of", "value": price, "due_utc": AS_OF}])
    return {"task_id": task_id, "bank_id": bank, "mode": mode, "market_id": f"kalshi:{task_id}", "ticker": task_id,
            "event_ticker": event, "stratum": stratum, "as_of": AS_OF, "snapshot": {"price": price}, "targets": specs,
            "family_snapshot": {}, "anchor": {"price": anchor} if anchor is not None else None}
