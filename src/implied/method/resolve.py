"""Resolver: outcomes and t+7 prices of logged forecast questions, appended to the hash chain as ``resolution`` entries.

    python -m implied.method resolve --targets <bank dir|targets.jsonl> [...] --chain resolutions.jsonl
        [--records records.jsonl ...] [--now TS] [--raw-dir DIR] [--dry-run]

For each forecast target (hidden_price / stale_anchor tasks have neither) of the given bank(s):

* ``price_t_plus_7``: once ``as_of + 7 days`` (+10 min) has passed, the D-49 rule price of the last hourly candle at or
  before that time and at most 24 h older (``bank.kalshi_live.anchor_prices`` with k = 0, the same call the smoke helper
  ``eval/method_smoke/t7_resolutions.py`` on method-m5 makes: one code path, not two), falling back to Kalshi's
  historical candle endpoint for a market that has since left the live one (as ``live.resolve.t7_kalshi`` does).
* ``outcome``: once the target's ``due_utc`` (the market's expiration) has passed, the market's own record
  (``GET /markets/{ticker}``), classified like ``live.resolve.final_kalshi`` (A. live-log: ``result`` yes/no = settled, a
  finalized market without a yes/no result = void) with one more state: ``unsettled`` (closed or determined but
  not paid out yet, or disputed).

Every answer is a ``resolution`` entry with payload ``{task_id, kind, value, resolved_at, status, ticker, observed_utc, ...,
raw_sha256}`` (the shape ``scoring.load_resolutions`` reads; the raw body is kept under ``--raw-dir``). Written: ``ok``
(value 0/1 or a price) and ``void`` (value null: a voided or scalar market is never scored; stored so that a second run
does not ask again). Not written, retried next run: not yet due, still open, unsettled, no candle near t+7, a request
that failed. Idempotent: a (task, kind) already in the chain is skipped, and the chain refuses duplicate keys.

The outcome's ``resolved_at`` is the market's ``settlement_ts`` (else the time we saw it); a t+7 price's is its due time.
No network in tests: ``resolve_once`` takes any object with ``get(path, params) -> bytes``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

from ..data.sources.kalshi import parse_candlesticks
from ..live.resolve import pick_t7
from .bank import kalshi_live
from .chain import Chain, ChainError
from .schema import iter_jsonl, parse_utc

__all__ = ["classify_market", "resolve_once", "load_targets", "main"]

HORIZON_DAYS = 7
T7_GRACE_S = 600                       # the t+7 candle is only asked for 10 minutes after the due time
KINDS = ("price_t_plus_7", "outcome")
SETTLED_STATUSES = ("determined", "finalized", "settled")
OPEN_STATES = ("initialized", "inactive", "active", "open")


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest().upper()


def classify_market(body: bytes) -> dict:
    """{state, value, settled_at} from a ``GET /markets/{ticker}`` body. state: settled (value 1.0 / 0.0), void (a market
    paid out neither yes nor no: voided, scalar), unsettled (closed, determined without a result, disputed), open."""
    d = json.loads(body)
    m = d.get("market", d) if isinstance(d, dict) else {}
    res = str(m.get("result") or "").strip().lower()
    status = str(m.get("status") or "").strip().lower()
    settled_at = m.get("settlement_ts") or m.get("settled_time") or None
    if res in ("yes", "no") and status not in ("disputed", "amended"):
        return {"state": "settled", "value": 1.0 if res == "yes" else 0.0, "settled_at": settled_at, "status": status}
    if status in ("disputed", "amended"):
        return {"state": "unsettled", "value": None, "settled_at": None, "status": status}
    if res in ("void", "scalar", "voided") or (status in ("finalized", "settled") and res not in ("yes", "no")):
        return {"state": "void", "value": None, "settled_at": settled_at, "status": status, "result": res}
    if status in OPEN_STATES:
        return {"state": "open", "value": None, "settled_at": None, "status": status}
    return {"state": "unsettled", "value": None, "settled_at": None, "status": status}


def _settled_iso(v: Any) -> Optional[str]:
    if v in (None, ""):
        return None
    try:
        if isinstance(v, (int, float)) or str(v).replace(".", "").isdigit():
            return _iso(float(v))
        return _iso(parse_utc(str(v)).timestamp())
    except (ValueError, TypeError):
        return None


def load_targets(paths: Iterable, records: Iterable = ()) -> list[dict]:
    """Forecast targets (those with a price_t_plus_7 or outcome spec) of the bank folders / targets.jsonl files; with
    ``records``, only the tasks that have a record there (record_id = ``<task_id>|...``)."""
    keep = None
    if records:
        keep = set()
        for p in records:
            for _, d in iter_jsonl(Path(p)):
                if isinstance(d, dict) and d.get("record_id"):
                    keep.add(str(d["record_id"]).split("|")[0])
    out = []
    for p in map(Path, paths):
        f = p / "targets" / "targets.jsonl" if p.is_dir() else p
        for line, d in iter_jsonl(f):
            if isinstance(d, Exception) or not isinstance(d, dict) or "task_id" not in d:
                raise ValueError(f"{f}:{line}: not a target line")
            if d.get("mode") == "forecast" and (keep is None or d["task_id"] in keep):
                out.append(d)
    return out


def _spec(t: dict, kind: str) -> Optional[dict]:
    return next((s for s in t.get("targets") or [] if s.get("kind") == kind), None)


def _save(raw_dir: Optional[Path], name: str, body: bytes) -> str:
    if raw_dir is not None:
        raw_dir.mkdir(parents=True, exist_ok=True)
        p = raw_dir / name
        if not p.exists():
            p.write_bytes(body)
    return _sha(body)


def _t7(fetch, t: dict, due_ts: int, raw_dir: Optional[Path]) -> Optional[dict]:
    row = {"series_ticker": t["series_ticker"], "ticker": t["ticker"]}
    err = None
    try:
        got = kalshi_live.anchor_prices(fetch, row, due_ts, ks=(0,)).get(0)
        if got is not None:
            return {"value": got["price"], "candle_ts": got["ts"], "price_source": got["source"],
                    "raw_sha256": got["raw_sha256"], "endpoint": "series candlesticks"}
    except Exception as e:  # a settled market can leave the live endpoint: try the historical one
        err = e
    try:
        body = fetch.get(f"historical/markets/{t['ticker']}/candlesticks",
                         {"start_ts": due_ts - 3 * 86400, "end_ts": due_ts + 3600, "period_interval": 60})
    except Exception as e:
        if err is not None:
            raise RuntimeError(f"no candle endpoint answered for {t['ticker']}: {err}; {e}") from e
        return None
    sha = _save(raw_dir, f"t7_{t['task_id']}.json", body)
    pts = parse_candlesticks(t["market_id"], json.loads(body))
    v = pick_t7(pts, due_ts)
    return None if v is None else {"value": v, "candle_ts": None, "price_source": "historical", "raw_sha256": sha,
                                   "endpoint": "historical candlesticks"}


def resolve_once(targets: Sequence[dict], chain: Chain, fetch, now: datetime, raw_dir: Optional[Path] = None,
                 dry_run: bool = False, say=print) -> dict:
    """Ask what is due and not yet in the chain; append the answers. Returns the counts and the lists."""
    now_ts = int(now.timestamp())
    have = {(e["payload"].get("task_id"), e["payload"].get("kind")) for e in chain.entries("resolution")
            if isinstance(e.get("payload"), dict)}
    got = {"asked": 0, "price_t_plus_7": 0, "outcome": 0, "void": 0, "already": 0, "not_due": 0, "open": 0,
           "unsettled": 0, "no_candle": 0, "errors": 0, "would_ask": 0, "details": []}
    items = []
    for t in targets:
        for kind in KINDS:
            spec = _spec(t, kind)
            if spec is None:
                continue
            if (t["task_id"], kind) in have:
                got["already"] += 1
                continue
            if kind == "price_t_plus_7":
                due = int(t["as_of_ts"]) + HORIZON_DAYS * 86400
                ready = now_ts >= due + T7_GRACE_S
            else:
                due = int(parse_utc(spec["due_utc"]).timestamp()) if spec.get("due_utc") else None
                ready = due is not None and now_ts >= due
            if not ready:
                got["not_due"] += 1
                got["details"].append({"task_id": t["task_id"], "kind": kind, "status": "not_due",
                                       "due": _iso(due) if due else None})
                continue
            items.append((t, kind, due))
    if dry_run:
        got["would_ask"] = len(items)
        got["details"] += [{"task_id": t["task_id"], "kind": k, "status": "would_ask", "due": _iso(d)} for t, k, d in items]
        return got
    new = []
    seen_market: dict = {}
    for t, kind, due in items:
        got["asked"] += 1
        observed = _iso(time.time())
        base = {"task_id": t["task_id"], "kind": kind, "ticker": t["ticker"], "market_id": t.get("market_id"),
                "observed_utc": observed, "resolver": "resolve-v0.1"}
        try:
            if kind == "price_t_plus_7":
                r = _t7(fetch, t, due, raw_dir)
                if r is None:
                    got["no_candle"] += 1
                    got["details"].append({"task_id": t["task_id"], "kind": kind, "status": "no_candle"})
                    continue
                payload = {**base, **r, "status": "ok", "resolved_at": _iso(due)}
            else:
                if t["ticker"] not in seen_market:  # one request per market, whatever the number of tasks on it
                    body = fetch.get(f"markets/{t['ticker']}")
                    seen_market[t["ticker"]] = (classify_market(body), _save(raw_dir, f"final_{t['ticker']}.json", body))
                c, sha = seen_market[t["ticker"]]
                if c["state"] in ("open", "unsettled"):
                    got[c["state"]] += 1
                    got["details"].append({"task_id": t["task_id"], "kind": kind, "status": c["state"],
                                           "market_status": c["status"]})
                    continue
                payload = {**base, "value": c["value"], "status": "ok" if c["state"] == "settled" else "void",
                           "market_status": c["status"], "raw_sha256": sha,
                           "resolved_at": _settled_iso(c.get("settled_at")) or observed}
                if c["state"] == "void":
                    payload["market_result"] = c.get("result")
        except Exception as e:
            got["errors"] += 1
            say(f"{kind} {t['ticker']}: {e}")
            got["details"].append({"task_id": t["task_id"], "kind": kind, "status": "error", "error": str(e)[:200]})
            continue
        new.append(("resolution", payload, f"{t['task_id']}|{kind}"))
        got["void" if payload["status"] == "void" else kind] += 1
        got["details"].append({"task_id": t["task_id"], "kind": kind, "status": payload["status"], "value": payload["value"]})
    if new:
        try:
            got["chain_entries"] = [e["seq"] for e in chain.append_many(new, unique_keys=True)]
        except ChainError as e:
            raise ChainError(f"nothing written: {e}")
    return got


def main(argv: Optional[Sequence[str]] = None) -> int:
    """0 ran (see the counts), 1 some request failed, 2 usage error."""
    ap = argparse.ArgumentParser(prog="python -m implied.method resolve", description=__doc__.split("\n")[0])
    ap.add_argument("--targets", required=True, nargs="+", help="bank folder(s) or targets.jsonl file(s)")
    ap.add_argument("--chain", required=True, help="the resolutions hash chain (JSONL; created if missing)")
    ap.add_argument("--records", nargs="*", default=[], help="only tasks with a record in these records.jsonl")
    ap.add_argument("--now", help="UTC time to resolve at (default: the clock)")
    ap.add_argument("--raw-dir", help="keep the response bodies here (default: <chain>.raw/)")
    ap.add_argument("--dry-run", action="store_true", help="list what is due; no request, nothing written")
    ap.add_argument("--only", nargs="+", help="only these tickers")
    try:
        a = ap.parse_args(list(argv) if argv is not None else None)
    except SystemExit as e:
        return int(e.code or 0)
    try:
        targets = load_targets(a.targets, a.records)
        if a.only:
            targets = [t for t in targets if t["ticker"] in set(a.only)]
        now = parse_utc(a.now) if a.now else datetime.now(timezone.utc)
        chain = Chain(a.chain)
        raw = Path(a.raw_dir) if a.raw_dir else Path(str(a.chain) + ".raw")
        r = resolve_once(targets, chain, kalshi_live.make_fetcher(), now, raw, a.dry_run, say=lambda s: print(s, file=sys.stderr))
    except (OSError, ValueError, KeyError, ChainError) as e:
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    r["n_targets"] = len(targets)
    print(json.dumps(r, indent=1))
    return 1 if r["errors"] else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
