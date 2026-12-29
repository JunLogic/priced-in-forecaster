"""Step F: code turns a pack and a judgement into a ForecastRecord, computes q, checks it and writes it.

* q: ``arithmetic.forecast_arithmetic`` (the method's one rule) over the ENABLED items in list order, prior = p0.
* The runner fills every number code computed: p0 and the base-rate block (from the logged tool answer), each market
  item's claim, URL and (with ``accept_default``) its log_lr. ``harness_checks`` verifies that the record still holds
  exactly those values (a model that typed a code number, or a claim that changed, fails).
* Web items (live arm) count only if their URL is in this run's retrieval log (the transcript), their date is <= as_of and
  their site is not denied; otherwise they are kept disabled and flagged.
* L1: ``l1.check_records`` with the logged base-rate answer as the run's tool output. One harness rule (D-92.5
  review): a large update carried by market inputs alone (code-computed, many traders, one registrable domain) makes the
  L1 ``large_update_sources`` failure a WARNING, ``market_large_update``; every other L1 failure fails the record. Only
  the code's defaults count as code-computed: a market item whose log_lr the MODEL typed is the model's push, and that may
  add at most 1, as L1 allows from one source.
* Market bounds (ladder neighbours, partition upper bound) are what the other prices allow without arbitrage. A q outside
  one FAILS the record (``market_bounds``, D-92.5) unless an enabled item that the model sized itself pushes q that way and
  its reason says so with the words "outside the bound" (the prompt asks for them).
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from ..arithmetic import forecast_arithmetic
from ..l1 import check_records, ARITH_TOL as L1_TOL
from ..provenance import SETUP_TOOL
from ..runners.denylist import denied_by
from ..schema import parse_when, parse_utc
from ..version import METHOD_VERSION
from . import HARNESS_VERSION
from .find import names_ticker
from .judge import PROMPT_VERSION
from .pack import br_output_text

BOUND_TOL = 1e-4  # the default log-LR that reaches a bound's edge is rounded, so q can miss the edge by about 1e-7
BOUND_REASON = re.compile(r"outside (?:the|its|this|that) (?:market |hard |coherence )*bounds?\b", re.I)

__all__ = ["finish", "harness_checks", "market_bound_checks", "write_outputs"]


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _direction(x: float) -> str:
    return "up" if x > 0 else "down" if x < 0 else "neutral"


def _norm(u: str) -> str:
    from ..l1 import normalise_url
    return normalise_url(u)


def build_evidence(pack: dict, judgement: dict, model_retrieved: list) -> tuple[list, list]:
    """(evidence items for the record, flags)."""
    as_of = pack["as_of"]
    by_id = {it["id"]: it for it in (judgement.get("items") or []) if isinstance(it, dict) and "id" in it}
    ev, flags = [], []
    for x in pack["market"]["items"]:
        j = by_id.get(x["id"], {})
        use = bool(j.get("use"))
        override = use and j.get("accept_default") is False
        lr = float(j["log_lr"]) if override else float(x["default_log_lr"])
        if override and abs(lr - float(x["default_log_lr"])) <= 1e-9 and x["default_log_lr"] != 0:
            flags.append(f"{x['id']}: override equals the code default (typed a code number); treated as accept_default")
            override = False
        reason = str(j.get("reason") or "").strip() or ("code default (not used)" if not use else "code default")
        ev.append({"id": x["id"], "claim": x["claim"], "source_url": x["source_url"], "published_at": as_of,
                   "retrieved_at": as_of, "direction": _direction(lr), "log_lr": lr,
                   "reason": (("override: " if override else "default: ") + reason)[:500], "enabled": use and lr != 0.0})
    for x in pack["news"]["items"]:
        j = by_id.get(x["id"], {})
        use = bool(j.get("use"))
        lr = float(j.get("log_lr") or 0.0) if use else 0.0
        ev.append({"id": x["id"], "claim": x["claim"], "source_url": x["source_url"], "published_at": x["published_at"],
                   "retrieved_at": as_of, "direction": _direction(lr), "log_lr": lr,
                   "reason": str(j.get("reason") or "")[:500], "enabled": use and lr != 0.0})
    seen = {_norm(r["url"]) for r in model_retrieved if r.get("url")}
    for k, w in enumerate(judgement.get("web_items") or [], 1):
        if not isinstance(w, dict):
            continue
        url, pub = str(w.get("source_url") or ""), str(w.get("published_at") or "")
        lr = float(w.get("log_lr") or 0.0)
        ok, why = True, []
        if _norm(url) not in seen:
            ok, why = False, why + ["URL not in this run's retrieval log"]
        try:
            if parse_when(pub) > parse_utc(as_of):
                ok, why = False, why + [f"published {pub} after as_of"]
        except (ValueError, TypeError):
            ok, why = False, why + [f"bad date {pub!r}"]
            pub = as_of[:10]
        if denied_by(url, pack["mode"] if pack["mode"] != "no_market" else "hidden_price"):
            ok, why = False, why + ["denied site"]
        if not ok:
            flags.append(f"w{k}: disabled ({'; '.join(why)})")
        ev.append({"id": f"w{k}", "claim": str(w.get("claim") or url)[:300], "source_url": url if url.startswith("http") else
                   "https://invalid.example/", "published_at": pub, "retrieved_at": as_of, "direction": _direction(lr),
                   "log_lr": lr, "reason": str(w.get("reason") or "")[:500], "enabled": ok and lr != 0.0})
    return ev, flags


def finish(pack: dict, judgement: dict, *, runner_id: str, model: str, model_tool_log: Optional[list] = None,
           model_retrieved: Optional[list] = None, transcript_path: Optional[str] = None,
           started_at: Optional[str] = None, extra_notes: str = "") -> dict:
    """-> {"record", "l1", "harness", "valid", "q"}."""
    model_retrieved = list(model_retrieved or [])
    ev, flags = build_evidence(pack, judgement, model_retrieved)
    p0 = float(pack["p0"])
    ar = forecast_arithmetic(p0, [e["log_lr"] for e in ev if e["enabled"]])
    br = pack["base_rate"]
    blk = dict(br["base_rate"])
    blk["tool"] = {"n": br["n"], "k": br["n_yes"], "rate": br["p0"], "query": br["query"], "query_hash": br["query_hash"],
                   "rate_event_weighted": br.get("p0_event_weighted"), "ci95": br.get("ci95"),
                   "ci95_event_weighted": br.get("ci95_event_weighted"), "n_model": None, "filled_by": "runner"}
    blk["n"] = br["n"]
    blk["p0"] = br["p0"]
    q = dict(pack["question"])
    tool_calls = [{"tool": SETUP_TOOL, "input": {"harness": HARNESS_VERSION, "prompt": PROMPT_VERSION,
                                                  "snapshot": pack["snapshot_id"], "news": pack["news"]["source"],
                                                  "market_inputs": len(pack["market"]["items"])}},
                  {"tool": "base-rate", "input": br["query"], "at": pack["as_of"], "filled_by": "runner"}]
    tool_calls += [{"tool": c["tool"], "input": c["input"], "at": c.get("at")} for c in pack["news"]["calls"]]
    tool_calls += [{"tool": t.get("tool") or t.get("name") or "?", "input": t.get("input"), "at": t.get("at")}
                   for t in (model_tool_log or [])]
    retrieval = list(pack["retrieval_log"]) + [{**r, "how": r.get("how") or "model"} for r in model_retrieved]
    notes = [f"{HARNESS_VERSION} / {PROMPT_VERSION}; snapshot {pack['snapshot_id']}; Step E by {model}."]
    if judgement.get("summary"):
        notes.append("Model summary: " + str(judgement["summary"])[:400])
    if flags:
        notes.append("Flags: " + "; ".join(flags))
    if extra_notes:
        notes.append(extra_notes)
    rec = {"record_id": pack["record_id"], "mode": pack["mode"], "as_of": pack["as_of"], "question": q,
           "base_rate": blk, "decomposition": None, "evidence": ev,
           "updates": {"prior_source": "base_rate", "prior": ar["prior"], "logit_prior": ar["logit_prior"],
                       "sum_log_lr": ar["sum_log_lr"], "logit_q_raw": ar["logit_q_raw"], "q_raw": ar["q_raw"]},
           "calibration": {"method": "identity", "params": {}, "q": ar["q"]}, "q": ar["q"], "coherence": [],
           "log": {"runner_id": runner_id, "model": model, "method_version": METHOD_VERSION, "tool_calls": tool_calls,
                   "retrieval_log": retrieval,
                   "market_price_seen": pack["_target"]["price"] if (pack.get("use_target_price") and pack.get("_target")) else None,
                   "anchor_price": None, "anchor_as_of": None, "transcript_path": transcript_path,
                   "started_at": started_at, "finished_at": _utc_now()},
           "chain": {"prev_hash": None, "hash": None}, "change_log": [], "notes": " ".join(notes)}
    l1 = check_records([rec], outputs={rec["record_id"]: [br_output_text(pack)]})
    rep = l1["records"][0]
    hc = harness_checks(rec, pack)
    checks = dict(rep["checks"])
    warn = list(rep.get("warnings") or [])
    lu = checks.get("large_update_sources")
    if lu and not lu.get("ok") and _market_only_push(rec):
        checks["large_update_sources"] = {"ok": True, "detail": "harness rule: " + str(lu.get("detail"))}
        warn.append(["market_large_update", "large update carried by code-computed market inputs (one registrable "
                     "domain): an L1 failure made a warning by the harness rule (D-92.5)"])
    bounds = market_bound_checks(rec["q"], pack)
    if bounds:
        hc["market_bounds"] = _bounds_verdict(rec, bounds)
    failed = [k for k, v in checks.items() if not v.get("ok")] + [k for k, v in hc.items() if not v["ok"]]
    return {"record": rec, "l1": {"checks": checks, "warnings": warn, "pass_raw_l1": rep["pass"]},
            "harness": hc, "flags": flags, "bounds": bounds, "valid": not failed, "failed": failed, "q": rec["q"]}


def _market_only_push(rec: dict) -> bool:
    en = [e for e in rec["evidence"] if e["enabled"]]
    s = sum(e["log_lr"] for e in en)
    sign = 1.0 if s > 0 else -1.0
    code = sign * sum(e["log_lr"] for e in en if e["id"].startswith("m") and e["reason"].startswith("default:"))  # net
    return code > 0 and abs(s) - code <= 1.0 + L1_TOL  # what is left without the code's part would pass L1 from one source


def harness_checks(rec: dict, pack: dict) -> dict:
    """Code-filled numbers are intact (the model typed none of them)."""
    out = {}
    bad = []
    if abs(rec["base_rate"]["p0"] - pack["p0"]) > 1e-12:
        bad.append("base_rate.p0 is not the tool's p0")
    if rec["base_rate"]["n"] != pack["base_rate"]["n"]:
        bad.append("base_rate.n is not the tool's n")
    if abs(rec["updates"]["prior"] - pack["p0"]) > 1e-12:
        bad.append("updates.prior is not p0")
    out["code_prior"] = {"ok": not bad, "detail": "; ".join(bad) or "p0, n and the prior are the tool's"}
    bad = []
    items = {x["id"]: x for x in pack["market"]["items"]}
    for e in rec["evidence"]:
        x = items.get(e["id"])
        if x is None:
            continue
        if e["claim"] != x["claim"] or e["source_url"] != x["source_url"]:
            bad.append(f"{e['id']}: claim or URL differs from the code's")
        if e["reason"].startswith("default:") and abs(e["log_lr"] - x["default_log_lr"]) > 1e-12:
            bad.append(f"{e['id']}: default log_lr {e['log_lr']} is not the code's {x['default_log_lr']}")
    out["code_market_items"] = {"ok": not bad, "detail": "; ".join(bad) or f"{len(items)} market items as computed"}
    tgt = pack.get("_target")
    if tgt and not pack.get("use_target_price"):
        leak = [e["id"] for e in rec["evidence"] if names_ticker(tgt["ticker"], e["claim"], pack.get("sisters"))]
        out["target_excluded"] = {"ok": not leak, "detail": f"target named in {leak}" if leak else
                                  "the target and its twins were denied; no item names the target"}
    return out


def market_bound_checks(q: float, pack: dict) -> list:
    out = []
    for b in pack["market"]["bounds"]:
        ok = b["lo"] - BOUND_TOL <= q <= b["hi"] + BOUND_TOL
        out.append({"item": b["item"], "lo": b["lo"], "hi": b["hi"], "q": q, "ok": ok})
    return out


def _bounds_verdict(rec: dict, bounds: list) -> dict:
    """D-92.5: q outside a hard bound needs an evidence item that explicitly gives the reason."""
    bad, why = [], []
    for b in bounds:
        if b["ok"]:
            continue
        sign = 1.0 if b["q"] > b["hi"] else -1.0
        said = [e["id"] for e in rec["evidence"] if e["enabled"] and e["log_lr"] * sign > 0
                and not e["reason"].startswith("default:") and BOUND_REASON.search(e["reason"])]
        (why if said else bad).append(f"{b['item']}: q {b['q']:.4f} is outside [{b['lo']:.4f}, {b['hi']:.4f}]"
                                      + (f", explained by {', '.join(said)}" if said else " and no item gives the reason"))
    return {"ok": not bad, "detail": "; ".join(bad + why) or f"q is inside {len(bounds)} market bounds"}


def write_outputs(out_dir, pack: dict, result: dict, judgement: dict, meta: dict, hide_target: bool = False) -> Path:
    """<out>/record.json, pack.json (the target kept in pack.json under _target), judgement.json, result.json.
    ``hide_target``: result.json leaves the target's price out (a session record that failed and may be corrected)."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    (d / "record.json").write_text(json.dumps(result["record"], indent=1, ensure_ascii=False), encoding="utf-8")
    (d / "pack.json").write_text(json.dumps(pack, indent=1, ensure_ascii=False), encoding="utf-8")
    (d / "judgement.json").write_text(json.dumps(judgement, indent=1, ensure_ascii=False), encoding="utf-8")
    res = {k: v for k, v in result.items() if k != "record"}
    res.update(meta=meta, target=None if hide_target else pack.get("_target"))
    (d / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    return d
