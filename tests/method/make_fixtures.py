"""Regenerate tests/method/fixtures/*.json (synthetic ForecastRecords) and expected.json.

    python tests/method/make_fixtures.py

All questions, ids and domains are SYNTHETIC (example.com/.org/.net, example.co.uk); no market
data is read. The computed fields are filled with implied.method.arithmetic, so every fixture
except bad01 passes L1. expected.json pins the arithmetic for the HTML demo (a JS mirror of
arithmetic.forecast_arithmetic must reproduce prior..q to 1e-6) and lists the L1 outcome of
checking each file alone ("pass", "failed_checks"); checking ALL fixtures together as one batch
adds the family checks (ladder, exclusive, conjunction), which all pass.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from implied.method.arithmetic import combine, recompute  # noqa: E402
from implied.method.version import METHOD_VERSION  # noqa: E402

AS_OF = "2026-11-20T00:00:00Z"


def ev(i, url, log_lr, published="2026-11-18", enabled=True, claim=None):
    direction = "up" if log_lr > 0 else ("down" if log_lr < 0 else "neutral")
    return {"id": f"e{i}", "claim": claim or f"Synthetic evidence item {i}.", "source_url": url,
            "published_at": published, "retrieved_at": "2026-11-20T00:10:00Z",
            "direction": direction, "log_lr": log_lr,
            "reason": "Synthetic: this report is more likely if YES than if NO." if log_lr > 0 else
                      ("Synthetic: this report is more likely if NO." if log_lr < 0 else
                       "Synthetic: equally likely either way."),
            "enabled": enabled}


def base(record_id, mode="forecast", p0=0.2, n=40, evidence=(), question=None, **kw):
    q = {"question_id": f"SYN-{record_id.upper()}", "text": f"Synthetic question {record_id}?",
         "resolution_criteria": "Resolves YES if the synthetic event happens by the deadline.",
         "deadline": "2026-12-31", "edge_cases": ["If the event is postponed, resolves NO."],
         "venue": "synthetic", "market_ticker": f"SYN-{record_id.upper()}",
         "event_ticker": "SYN-EVENT", "family_id": None, "family_relation": None}
    q.update(question or {})
    rec = {
        "record_id": record_id, "mode": mode, "as_of": AS_OF, "question": q,
        "base_rate": {"reference_class": "Synthetic reference class of similar past events.",
                      "p0": p0, "n": n, "source": "https://data.example.org/reference-class",
                      "computation": f"(k + 1) / (n + 2) with n = {n}",
                      "source_published_at": "2026-10-01"},
        "decomposition": None, "evidence": list(evidence),
        "updates": {"prior_source": "base_rate", "prior": 0.0, "logit_prior": 0.0, "sum_log_lr": 0.0,
                    "logit_q_raw": 0.0, "q_raw": 0.0},
        "calibration": {"method": "identity", "params": {}, "q": 0.0}, "q": 0.0, "coherence": [],
        "log": {"runner_id": "synthetic-runner", "model": "synthetic-model",
                "method_version": METHOD_VERSION,
                "tool_calls": [{"tool": "WebSearch", "input": "synthetic query"}],
                "retrieval_log": [{"url": u, "retrieved_at": "2026-11-20T00:10:00Z"}
                                  for u in ["https://data.example.org/reference-class",
                                            *(e["source_url"] for e in evidence)]],
                "market_price_seen": 0.25 if mode == "forecast" else None,
                "anchor_price": None, "anchor_as_of": None, "transcript_path": None,
                "started_at": "2026-11-20T00:00:05Z", "finished_at": "2026-11-20T00:20:00Z"},
        "chain": {"prev_hash": None, "hash": None}, "change_log": [], "notes": "SYNTHETIC fixture",
    }
    for k, v in kw.items():
        rec[k] = v
    return rec


def finish(rec):
    """Fill updates/calibration/q from the inputs with the arithmetic rule."""
    if rec["decomposition"]:
        d = rec["decomposition"]
        d["combined_p"] = combine(d["formula"], {s["id"]: s["p"] for s in d["sub_questions"]},
                                  d.get("expression"))
    r = recompute(rec)
    rec["updates"] = {"prior_source": r["prior_source"], "prior": r["prior"],
                      "logit_prior": r["logit_prior"], "sum_log_lr": r["sum_log_lr"],
                      "logit_q_raw": r["logit_q_raw"], "q_raw": r["q_raw"]}
    rec["calibration"]["q"] = r["q"]
    rec["q"] = r["q"]
    return rec


def sub(i, p):
    return {"id": f"s{i}", "text": f"Synthetic sub-question {i}?", "p": p,
            "reason": "Synthetic sub-question probability."}


def build() -> dict:
    out = {}
    # 1. worked example A of SKILL.md: p0 0.20, +0.70, -0.30 -> q_raw 0.271645
    out["fx01_forecast_base_rate"] = finish(base(
        "fx01_forecast_base_rate", p0=0.2,
        evidence=[ev(1, "https://www.example.com/a", 0.7), ev(2, "https://example.org/b", -0.3)]))
    # 2. worked example B: product 0.6 * 0.5 = 0.30 prior; +0.9 +0.4 from two domains (sum 1.3 > 1)
    r = base("fx02_hidden_price_decomposition", mode="hidden_price", p0=0.25,
             evidence=[ev(1, "https://news.example.com/c", 0.9), ev(2, "https://example.org/d", 0.4)])
    r["decomposition"] = {"sub_questions": [sub(1, 0.6), sub(2, 0.5)], "formula": "product",
                          "expression": None, "combined_p": 0.0}
    r["updates"]["prior_source"] = "decomposition"
    out[r["record_id"]] = finish(r)
    # 3. large update with a disabled item: enabled sum 1.2; up-items on example.com and example.co.uk
    out["fx03_large_update_disabled"] = finish(base(
        "fx03_large_update_disabled", p0=0.3,
        evidence=[ev(1, "https://www.example.com/e", 0.8),
                  ev(2, "https://wire.example.co.uk/f", 0.6),
                  ev(3, "https://example.net/g", 1.5, enabled=False),
                  ev(4, "https://example.com/h", -0.2)]))
    # 4. stale anchor 0.40 (k = 5 days) with H1 calibration
    r = base("fx04_stale_anchor_h1", mode="stale_anchor", p0=0.4, n=1,
             evidence=[ev(1, "https://example.org/i", -0.25, published="2026-11-17T09:30:00Z")])
    r["base_rate"].update(reference_class="Market price at the anchor time.", source="task anchor",
                          computation="p0 = anchor price", source_published_at=None)
    r["log"].update(anchor_price=0.4, anchor_as_of="2026-11-15T00:00:00Z")
    r["calibration"] = {"method": "H1", "params": {"a": 0.05, "b": 0.9, "w": 0.1, "base_rate": 0.35},
                        "q": 0.0}
    out[r["record_id"]] = finish(r)
    # 5. no market, noisy_or 0.10 / 0.15 -> 0.235 prior; one neutral item
    r = base("fx05_noisy_or_no_market", mode="no_market", p0=0.2,
             evidence=[ev(1, "https://example.com/j", 0.0), ev(2, "https://example.net/k", 0.3)],
             question={"venue": None, "market_ticker": None, "event_ticker": None})
    r["decomposition"] = {"sub_questions": [sub(1, 0.1), sub(2, 0.15)], "formula": "noisy_or",
                          "expression": None, "combined_p": 0.0}
    r["updates"]["prior_source"] = "decomposition"
    out[r["record_id"]] = finish(r)
    # 6. custom expression kept for information; prior from the base rate
    r = base("fx06_custom_expression", p0=0.45, evidence=[ev(1, "https://example.org/l", 0.2)])
    r["decomposition"] = {"sub_questions": [sub(1, 0.8), sub(2, 0.3), sub(3, 0.4)],
                          "formula": "custom_expression", "expression": "s1 * (s2 + s3 - s2 * s3)",
                          "combined_p": 0.0}
    out[r["record_id"]] = finish(r)
    # 7-8. a ladder family: P(X >= 3) >= P(X >= 4)
    for name, key, p0 in (("fx07_ladder_t3", 3.0, 0.6), ("fx08_ladder_t4", 4.0, 0.3)):
        out[name] = finish(base(name, p0=p0, question={
            "family_id": "SYN-FAM-LADDER",
            "family_relation": {"ladder": {"ladder_id": "default", "order_key": key,
                                           "monotone": "nonincreasing"},
                                "exclusive": None, "implies": []}}))
    # 9-10. an exhaustive pair of exclusive outcomes summing to 1
    for name, p0 in (("fx09_exclusive_a", 0.7), ("fx10_exclusive_b", 0.3)):
        out[name] = finish(base(name, p0=p0, question={
            "family_id": "SYN-FAM-EXCL",
            "family_relation": {"ladder": None, "implies": [],
                                "exclusive": {"group": "default", "exhaustive": True, "n_outcomes": 2}}}))
    # 11-12. conjunction: q(A and B) <= q(A), with a declared coherence entry
    out["fx11_event_a"] = finish(base("fx11_event_a", p0=0.5, question={
        "family_id": "SYN-FAM-CONJ", "family_relation": {"implies": []}}))
    r = base("fx12_a_and_b", p0=0.3, question={
        "family_id": "SYN-FAM-CONJ",
        "family_relation": {"implies": [{"question_id": "SYN-FX11_EVENT_A", "kind": "conjunction"}]}})
    r = finish(r)
    r["coherence"] = [{"related_question_id": "SYN-FX11_EVENT_A", "relation": "implies",
                       "constraint": "q(self) <= q(SYN-FX11_EVENT_A)",
                       "values": {"self": r["q"], "SYN-FX11_EVENT_A": 0.5}, "ok": True}]
    out[r["record_id"]] = r
    # bad01: a deliberately failing record for the demo (built from fx01)
    b = copy.deepcopy(out["fx01_forecast_base_rate"])
    b["record_id"] = "bad01_violations"
    b["question"]["question_id"] = "SYN-BAD01"
    b["base_rate"]["n"] = None                                   # base_rate: no n
    b["evidence"][0]["published_at"] = "2026-11-21"              # source_dates: after as_of
    b["evidence"][0]["log_lr"] = 1.6                             # large update, one domain
    b["evidence"][1]["log_lr"] = 0.0                             # direction "down" but 0
    b["updates"]["q_raw"] = 0.5                                  # arithmetic: wrong q_raw
    out["bad01_violations"] = b
    return out


def expected(records: dict) -> dict:
    from implied.method.l1 import check_records
    exp = {}
    for name, rec in records.items():
        rep = check_records([rec])["records"][0]
        r = recompute(rec)
        exp[name] = {"pass": rep["pass"],
                     "failed_checks": sorted(k for k, v in rep["checks"].items() if not v["ok"]),
                     **{k: r[k] for k in ("prior", "logit_prior", "sum_log_lr", "logit_q_raw",
                                          "q_raw", "q")}}
    return exp


def main() -> None:
    out_dir = HERE / "fixtures"
    out_dir.mkdir(exist_ok=True)
    from implied.method.schema import record_from_dict, record_to_dict
    # canonical form = what the schema dumps (defaults filled), so fixtures round-trip exactly
    records = {k: record_to_dict(record_from_dict(v)) for k, v in build().items()}
    for name, rec in records.items():
        (out_dir / f"{name}.json").write_text(json.dumps(rec, indent=2) + "\n",
                                             encoding="utf-8", newline="\n")
    (out_dir / "expected.json").write_text(json.dumps(expected(records), indent=2) + "\n",
                                           encoding="utf-8", newline="\n")
    print(f"wrote {len(records)} fixtures + expected.json to {out_dir}")


if __name__ == "__main__":
    main()
