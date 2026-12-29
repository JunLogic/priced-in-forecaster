"""The forecast log and ``python -m implied.method scoreboard`` (WORKLIST_dec21b item 2).

Every ``/forecast`` run (Claude or local) appends one line to ``skill_data\\forecast_log.jsonl`` (append-only). The scoreboard asks
Kalshi's public API whether the logged markets have settled (one request per open question, each answer asked for once and kept in
``skill_data\\outcomes.json``), scores the resolved ones and writes ``DEMO\\scoreboard.html``.

Rules, fixed before any logged question had resolved:

* Scores: Brier (y - p)^2 and log loss, lower is better, for q, for the base rate p0 and for the market price at forecast time.
* Headline numbers use forecasts whose record passed its checks. Failed records are listed with their score and counted apart.
* The comparison with the market uses only forecasts that have a market price and did not see it.
* A forecast finished after the question settled is never scored. A void market is never scored.
* Several forecasts of one event are one cluster: the 95% interval is a cluster bootstrap, shown from ``MIN_CLUSTERS`` events.
* The page says SMOKE until ``SMOKE_N`` different questions have resolved, and it never claims to beat the market.
* A free-text question has no market: Arjun gives its answer AND when it became known, with
  ``--outcome <question id>=yes|no|void@<UTC time>`` (54-M1, 21 Dec 2026: the time typed is the answer's ``resolved_at``, so a
  forecast made after the event is "made after the answer"; an answer without a time, or with a future one, is refused).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Sequence

from . import skill_data as K
from .home import project_path
from .page import CSS, _e

__all__ = ["entry", "append", "read_log", "build", "summarise", "render", "set_outcome", "main"]

SMOKE_N = 30
MIN_CLUSTERS = 5
DEMO = Path(os.environ.get("IMPLIED_DEMO_DIR") or project_path("DEMO"))


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log_path() -> Path:
    return K.DEFAULT_ROOT / "forecast_log.jsonl"


# ------------------------------------------------------------------ the log
def entry(folder, source: str = "forecast", batch: Optional[str] = None) -> dict:
    """The log line of one finished forecast folder (record.json + result.json). ``batch``: a track-record batch id."""
    d = Path(folder)
    rec = json.loads((d / "record.json").read_text(encoding="utf-8"))
    res = json.loads((d / "result.json").read_text(encoding="utf-8"))
    q, tgt = rec["question"], res.get("target") or {}
    made = rec["log"].get("finished_at") or rec["as_of"]
    report = str((d / "report.html").resolve())
    return {"id": hashlib.sha256(f"{report}|{made}".encode("utf-8")).hexdigest()[:12], "time": made, "source": source,
            "question": q["text"], "question_id": q["question_id"], "ticker": q.get("market_ticker"),
            "cluster": q.get("event_ticker") or q["question_id"], "deadline": q.get("deadline"),
            "q": rec["q"], "p0": rec["base_rate"]["p0"], "market_price": tgt.get("price") if tgt.get("exact", True) else None,  # v0.4: the nearest market of a free-text question is no benchmark
            "market_price_seen": rec["log"].get("market_price_seen") is not None or bool(res.get("price_seen")), "prices_as_of": rec["as_of"],
            "model": rec["log"]["model"], "valid": bool(res.get("valid")), "failed": res.get("failed") or [],
            "record_id": rec["record_id"], "report": report, **({"batch": batch} if batch else {})}


def read_log(path=None) -> list:
    p = Path(path or log_path())
    if not p.is_file():
        return []
    out = []
    for line in p.read_text(encoding="utf-8", errors="replace").split("\n"):
        if line.strip():
            try:
                out.append(json.loads(line))
            except ValueError:  # a torn last line (the PC stopped mid-write)
                continue
    return out


def append(folder, path=None, source: str = "forecast", batch: Optional[str] = None) -> Optional[dict]:
    """Append the folder's forecast; None if this very forecast (folder and finish time) is already there."""
    p = Path(path or log_path())
    e = entry(folder, source, batch)
    if any(x.get("id") == e["id"] for x in read_log(p)):
        return None
    p.parent.mkdir(parents=True, exist_ok=True)
    torn = p.is_file() and p.stat().st_size and not p.read_bytes().endswith(b"\n")  # the PC stopped mid-write: begin a new line, or this forecast is lost with it
    with open(p, "a", encoding="utf-8") as f:
        f.write(("\n" if torn else "") + json.dumps(e, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return e


# ------------------------------------------------------------------ outcomes
def make_fetch():
    from ...live.collect import Fetcher
    from ..bank.kalshi_live import KALSHI_PUBLIC_URL, MIN_INTERVAL_S
    return Fetcher(KALSHI_PUBLIC_URL, min_interval=MIN_INTERVAL_S, user_agent=K.USER_AGENT)


def _load_outcomes(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if Path(path).is_file() else {}


def _save_outcomes(path: Path, oc: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    K._write_json(Path(path), oc)


def set_outcome(path, question_id: str, answer: str, known_at: Optional[str] = None) -> None:
    """Arjun's own answer for a free-text question: yes, no or void, and the UTC time the answer became known (``known_at``,
    e.g. 2026-12-19T12:00Z). That time is the answer's ``resolved_at``; forecasts at or after it are never scored."""
    a = str(answer).strip().lower()
    if a not in ("yes", "no", "void"):
        raise ValueError("the answer must be yes, no or void")
    if not known_at:
        raise ValueError("say when the answer became known: ID=yes@2026-12-19T12:00Z (UTC)")
    try:
        when = datetime.fromisoformat(str(known_at).strip().replace("Z", "+00:00"))
    except ValueError:
        raise ValueError(f"say when the answer became known as a UTC time like 2026-12-19T12:00Z, not {known_at!r}") from None
    if when.tzinfo is None:
        raise ValueError(f"say when the answer became known with a time zone (Z for UTC), not {known_at!r}")
    when = when.astimezone(timezone.utc)
    if when > datetime.now(timezone.utc):
        raise ValueError(f"{known_at} is in the future: enter the answer once it is known")
    oc = _load_outcomes(Path(path))
    oc[question_id] = {"state": "void" if a == "void" else "settled", "value": {"yes": 1, "no": 0}.get(a),
                       "resolved_at": when.strftime("%Y-%m-%dT%H:%M:%SZ"), "observed_at": _now(), "by": "entered by hand"}
    _save_outcomes(Path(path), oc)


KALSHI = "Kalshi public API"


def _ask(fetch, ticker: str) -> dict:
    from ..resolve import _settled_iso, classify_market
    body = fetch.get(f"markets/{ticker}")
    c = classify_market(body)
    if c["state"] in ("settled", "void") and c["status"] not in ("finalized", "settled"):   # 62-S5: it can still be amended
        c = {**c, "state": "unsettled", "value": None}
    m = json.loads(body)
    return {"state": c["state"], "value": None if c["value"] is None else int(c["value"]),
            "resolved_at": _settled_iso(c.get("settled_at")) or _now(), "closed_at": _settled_iso(m.get("market", m).get("close_time")),
            "observed_at": _now(), "by": KALSHI}


# ------------------------------------------------------------------ scores
def _score(r: dict) -> None:
    from ...live.score import brier, logloss
    y = r["outcome"]
    r["brier"], r["log_loss"] = brier(y, r["q"]), logloss(y, r["q"])
    r["brier_p0"], r["log_loss_p0"] = brier(y, r["p0"]), logloss(y, r["p0"])
    if r.get("market_price") is not None:
        r["brier_market"], r["log_loss_market"] = brier(y, r["market_price"]), logloss(y, r["market_price"])


def _group(rows: list) -> dict:
    from ...live.score import _cluster_mean_ci
    done = [r for r in rows if r["status"] == "resolved" and r["valid"]]
    mean = lambda xs: statistics.fmean(xs) if xs else None  # noqa: E731
    vs = [r for r in done if r.get("market_price") is not None and not r.get("market_price_seen")]
    by: dict = {}
    for r in vs:
        by.setdefault(r["cluster"], []).append(r["brier"] - r["brier_market"])
    ci = _cluster_mean_ci(by) if len(by) >= MIN_CLUSTERS else {}
    return {"n_logged": len(rows), "n_forecasts": len(done), "n_questions": len({r["question_id"] for r in done}),
            "n_invalid_resolved": sum(r["status"] == "resolved" and not r["valid"] for r in rows),
            "brier": mean([r["brier"] for r in done]), "log_loss": mean([r["log_loss"] for r in done]),
            "brier_p0": mean([r["brier_p0"] for r in done]), "log_loss_p0": mean([r["log_loss_p0"] for r in done]),
            "vs_market": {"n": len(vs), "n_events": len(by), "brier": mean([r["brier"] for r in vs]),
                          "brier_market": mean([r["brier_market"] for r in vs]),
                          "log_loss": mean([r["log_loss"] for r in vs]),
                          "log_loss_market": mean([r["log_loss_market"] for r in vs]),
                          "brier_diff": mean([r["brier"] - r["brier_market"] for r in vs]), "ci95": ci.get("ci95")}}


def summarise(rows: list, errors: list) -> dict:
    for r in rows:
        if r["status"] == "resolved":
            _score(r)
    models = sorted({r["model"] for r in rows})
    return {"made_at": _now(), "rows": rows, "errors": errors, "summary": {
        "all": _group(rows), "by_model": {m: _group([r for r in rows if r["model"] == m]) for m in models}}}


def build(log, outcomes, fetch=None, say: Callable = lambda m: None) -> dict:
    """Read the log, ask for the answers that are still open (``fetch=None``: ask nothing), score. A settled or void answer is
    kept and never asked for again, except once a Kalshi answer stored before ``closed_at`` existed (62-S8)."""
    oc = _load_outcomes(Path(outcomes))
    before = dict(oc)
    rows, errors, asked, new = [], [], {}, {}
    for e in read_log(log):
        r = dict(e)
        tk, key = e.get("ticker"), e["question_id"]
        o = oc.get(key)
        undated = o is not None and o.get("by") == KALSHI and "closed_at" not in o
        if (o is None or undated) and tk and fetch is not None:
            if tk not in asked:
                try:
                    asked[tk] = _ask(fetch, tk)
                except Exception as ex:  # noqa: BLE001 - shown on the page, retried next time
                    asked[tk] = None
                    errors.append(f"{tk}: {type(ex).__name__}: {str(ex)[:160]}")
                    say(errors[-1])
            o = asked[tk] or o
            if asked[tk] and o["state"] in ("settled", "void"):
                oc[key] = new[key] = o
        if o is None:
            r["status"] = "needs your answer" if not tk else "not checked"
        elif o["state"] == "void":
            r["status"] = "void"
        elif o["state"] != "settled":
            r["status"] = {"open": "open", "unsettled": "waiting"}[o["state"]]
        elif max(r["time"], r["prices_as_of"]) >= min(o["resolved_at"], o.get("closed_at") or o["resolved_at"]):  # 62-M1: the close counts
            r["status"] = "made after the answer"
        else:
            r.update(status="resolved", outcome=o["value"], resolved_at=o["resolved_at"], answer_by=o["by"])
        rows.append(r)
    if new:
        now = _load_outcomes(Path(outcomes))   # 62-S6: an answer typed meanwhile stays
        _save_outcomes(Path(outcomes), {**now, **{k: v for k, v in new.items() if k not in now or now[k] == before.get(k)}})
    return summarise(rows, errors)


# ------------------------------------------------------------------ track-record batches
def batch_meta(root) -> dict:
    """{batch id: {n, folder, sha_ok, questions}} from ``<root>/track_record/*/questions.json`` (the frozen draws)."""
    out = {}
    base = Path(root) / "track_record"
    for qf in sorted(base.glob("*/questions.json")) if base.is_dir() else []:
        try:
            bank = json.loads(qf.read_text(encoding="utf-8"))
            fr = json.loads((qf.parent / "frozen.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        out[bank["batch"]] = {"n": bank["n"], "folder": qf.parent.name, "drawn_at": bank.get("drawn_at"),
                              "sha_ok": hashlib.sha256(qf.read_bytes()).hexdigest() == fr.get("questions_sha256"),
                              "questions": [{k: q.get(k) for k in ("ticker", "title", "yes_sub_title", "topic", "stratum",
                                                                    "resolves_by")} for q in bank["questions"]]}
    return out


def _batch_day(bid: str) -> str:
    import re
    m = re.search(r"(\d{4})(\d{2})(\d{2})", bid)
    if not m:
        return bid
    return datetime(int(m[1]), int(m[2]), int(m[3])).strftime("%d %b").lstrip("0")


def _model_name(m: str) -> str:
    return "Sonnet" if "sonnet" in m else m.replace("ollama:", "").replace("ollama-think:", "") or m


def batch_section(rep: dict, batches: dict) -> str:
    """One card per track-record batch: size per model, how many resolved, and a timeline of the resolve dates."""
    out = []
    for bid, b in sorted(batches.items()):
        rows = [r for r in rep["rows"] if r.get("batch") == bid]
        st: dict = {}
        for r in rows:
            st.setdefault(r.get("ticker"), set()).add(r["status"])
        res_t = {r["ticker"]: r.get("outcome") for r in rows if r["status"] == "resolved"}
        n_res = len(res_t)
        state = "unresolved" if n_res == 0 else f"{n_res} of {b['n']} questions resolved"
        models: dict = {}
        for r in rows:
            g = models.setdefault(r["model"], {"logged": set(), "valid": 0})
            g["logged"].add(r["ticker"])
            g["valid"] += int(r["valid"])
        mlines = "".join(f"<li>{_e(_model_name(m))} (<code>{_e(m)}</code>): {len(g['logged'])} of {b['n']} questions forecast, "
                         f"{g['valid']} valid records</li>" for m, g in sorted(models.items())) or "<li>no forecast logged yet</li>"
        days: dict = {}
        for q in b["questions"]:
            days.setdefault(q["resolves_by"] or "unknown", []).append(q)
        most = max((len(v) for v in days.values()), default=1)

        def chip(q):
            o = res_t.get(q["ticker"])
            cls = "ok" if o == 1 else "bad" if o == 0 else ""
            lab = {1: "YES", 0: "NO"}.get(o, "open")
            title = f'{q["title"]} ({q.get("topic")}, {q.get("stratum")})'
            return f'<span class="badge {cls}" title="{_e(title)}">{_e(q["ticker"])}: {lab}</span>'
        tl = "".join(
            f'<tr><td style="white-space:nowrap">{_e(d)}</td><td style="width:40%"><div style="background:#5b7bd5;height:12px;'
            f'border-radius:3px;width:{100 * len(v) / most:.0f}%"></div></td><td class="num">{len(v)}</td>'
            f'<td>{"".join(chip(q) for q in v)}</td></tr>' for d, v in sorted(days.items()))
        warn = "" if b["sha_ok"] else ' <span class="badge bad">questions.json changed after the freeze</span>'
        out.append(f"""<h2>Track record batch {_e(_batch_day(bid))} (n = {b["n"]} per model), {_e(state)}{warn}</h2>
<div class="card"><p class="muted">Batch <code>{_e(bid)}</code>: {b["n"]} open Kalshi questions drawn and frozen (SHA-256 in
<code>skill_data&#92;track_record&#92;{_e(b["folder"])}&#92;frozen.json</code>) before any forecast, then forecast once by each model. The
market price at forecast time is stored. We did not show it to the model, but a web search showed Sonnet one (contempt of Congress; see the track record). Answers come from Kalshi as the markets settle.</p>
<ul>{mlines}</ul>
<h3>When the answers are due</h3>
<table><thead><tr><th>closes</th><th></th><th>questions</th><th>tickers (hover for the question)</th></tr></thead><tbody>{tl}</tbody></table>
</div>""")
    return "".join(out)


# ------------------------------------------------------------------ the page
def _f(x, n: int = 3) -> str:
    return "&mdash;" if x is None else f"{x:.{n}f}"


def _href(report: str, base: Path) -> str:
    p = Path(report)
    try:
        return p.resolve().relative_to(Path(base).resolve()).as_posix()
    except ValueError:
        return p.as_uri() if p.is_absolute() else p.as_posix()


def render(rep: dict, base, batches: Optional[dict] = None) -> str:
    """The scoreboard page (self-contained HTML). ``base``: the folder it is written to, for relative links."""
    a = rep["summary"]["all"]
    n = a["n_questions"]
    label = (f"SMOKE: {n} of {SMOKE_N} resolved questions. This is far too few to say how good the forecasts are; the numbers can "
             "flip with the next answer." if n < SMOKE_N else
             f"{n} resolved questions, chosen by hand, not a random sample. Read the interval, not only the mean.")

    def line(name, g):
        v = g["vs_market"]
        ci = f'[{v["ci95"][0]:+.3f}, {v["ci95"][1]:+.3f}]' if v["ci95"] else "too few"
        diff = "&mdash;" if v["brier_diff"] is None else f'{v["brier_diff"]:+.3f}'
        return (f'<tr><td>{_e(name)}</td><td class="num">{g["n_logged"]}</td><td class="num">{g["n_forecasts"]}</td>'
                f'<td class="num">{g["n_questions"]}</td><td class="num">{_f(g["brier"])}</td><td class="num">{_f(g["brier_p0"])}</td>'
                f'<td class="num">{_f(g["log_loss"])}</td><td class="num">{v["n"]}</td><td class="num">{_f(v["brier"])}</td>'
                f'<td class="num">{_f(v["brier_market"])}</td><td class="num">{diff}</td><td class="num">{ci}</td></tr>')

    def row(r):
        ans = {1: "YES", 0: "NO"}.get(r.get("outcome")) if r["status"] == "resolved" else None
        st = f"resolved {ans}" if ans else r["status"]
        if r["status"] == "needs your answer":
            st += f'<br><span class="muted"><code>{_e(r["question_id"])}</code></span>'
        seen = ' <span class="badge warn">price was shown to the model</span>' if r.get("market_price_seen") else ""
        ok = "" if r["valid"] else ' <span class="badge bad">checks failed</span>'
        return (f'<tr><td>{_e(r["time"][:10])}</td><td><a href="{_e(_href(r["report"], Path(base)))}">{_e(r["question"])}</a>{ok}{seen}</td>'
                f'<td>{_e(r["model"])}</td><td class="num">{_f(r["q"])}</td><td class="num">{_f(r["p0"])}</td>'
                f'<td class="num">{_f(r.get("market_price"))}</td><td>{st}</td><td class="num">{_f(r.get("brier"))}</td>'
                f'<td class="num">{_f(r.get("brier_market"))}</td></tr>')
    rows = sorted(rep["rows"], key=lambda r: (r["status"] != "resolved", r["time"]), reverse=False)
    err = "".join(f"<li>{_e(x)}</li>" for x in rep["errors"])
    head = ('<tr><th>who judged</th><th>logged</th><th>scored</th><th>questions</th><th>Brier, forecast</th><th>Brier, base rate</th>'
            '<th>log loss, forecast</th><th>with a market</th><th>Brier, forecast</th><th>Brier, market price</th>'
            '<th>difference</th><th>95% interval</th></tr>')
    invalid = (f'<p class="muted">{a["n_invalid_resolved"]} resolved forecast(s) failed their checks: listed below, left out of the '
               'averages.</p>' if a["n_invalid_resolved"] else "")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Forecast scoreboard</title><style>{CSS}</style></head><body><main>
<div class="banner"><b>{_e(label)}</b></div>
<h1>Forecast scoreboard</h1>
<p class="muted">The forecasts in this computer’s log, and how they turned out. Updated {_e(rep["made_at"][:16].replace("T", " "))} UTC.
<a href="track_record.html">Back to the track record</a></p>
<div class="card"><table><thead>{head}</thead><tbody>{line("all", a)}{"".join(line(m, g) for m, g in rep["summary"]["by_model"].items())}
</tbody></table>{invalid}
<p class="muted">Brier score: the squared miss, 0 is perfect, 0.25 is what a constant 50% gets; lower is better. The difference is
forecast minus market price on the same questions (negative = the forecast missed by less). The market price is the one at the time of
the forecast. We did not show it to the model, but a web search can bring a price up. The interval appears from {MIN_CLUSTERS} different events on.</p></div>
{batch_section(rep, batches or {})}
<h2>All forecasts ({len(rows)})</h2>
<div class="card"><table><thead><tr><th>made</th><th>question</th><th>who judged</th><th>forecast q</th><th>base rate p0</th>
<th>market price then</th><th>answer</th><th>Brier, forecast</th><th>Brier, market</th></tr></thead>
<tbody>{"".join(row(r) for r in rows) or '<tr><td colspan=9>no forecast logged yet</td></tr>'}</tbody></table></div>
{f'<h2>Could not be checked</h2><div class="card"><ul>{err}</ul></div>' if err else ""}
</main></body></html>"""


# ------------------------------------------------------------------ CLI
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m implied.method scoreboard", description=__doc__.split("\n")[0])
    ap.add_argument("--log", default=None, help="default: skill_data/forecast_log.jsonl")
    ap.add_argument("--out", default=str(DEMO / "scoreboard.html"))
    ap.add_argument("--backfill", nargs="*", default=[], metavar="DIR", help="log these finished forecast folders first")
    ap.add_argument("--outcome", action="append", default=[], metavar="ID=yes|no|void@UTC",
                    help="the answer of a free-text question and when it became known, e.g. ID=yes@2026-12-19T12:00Z")
    ap.add_argument("--offline", action="store_true", help="ask for no new answers")
    a = ap.parse_args(argv)
    log = Path(a.log) if a.log else log_path()
    oc = log.parent / "outcomes.json"
    added = sum(append(d, log, source="backfill") is not None for d in a.backfill)
    known = {r["question_id"] for r in read_log(log) if not r.get("ticker")}
    for x in a.outcome:
        qid, _, ans = x.rpartition("=")
        ans, _, when = ans.partition("@")
        if qid not in known:
            print(f"error: {qid!r} is not a free-text question in the log. Known: {sorted(known)}", file=sys.stderr)
            return 2
        try:
            set_outcome(oc, qid, ans, when or None)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    rep = build(log, oc, fetch=None if a.offline else make_fetch(), say=lambda m: print(m, file=sys.stderr))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(rep, out.parent, batch_meta(log.parent)), encoding="utf-8")
    s: dict = {}
    for r in rep["rows"]:
        s[r["status"]] = s.get(r["status"], 0) + 1
    print(json.dumps({"page": str(out), "logged": len(rep["rows"]), "backfilled": added, "status": s,
                      "summary": rep["summary"]["all"], "errors": rep["errors"]}, indent=1))
    return 1 if rep["errors"] else 0
