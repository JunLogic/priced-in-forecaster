"""Tools of the local arm (G0) that the frontier arm (B) has too, for ollama's NATIVE tool API (``/api/chat`` with ``tools``).

D-87.6: G0 gets the same tools as B, so the comparison is between models, not between tool sets.

* ``base_rate``: the base-rate service (``python -m implied.method base-rate``, ``signals.base_rate.query``). The runner, not
  the model, sets ``--as-of`` (the task's as_of) and ``--exclude-event`` (the task's own event), so the target's own event is
  always removed or refused; ``--open-price`` is refused in hidden_price and stale_anchor mode (that price is the target's).
* ``update_sizes`` (WS-4f): how far prices moved on past CPI, jobs and Fed days (``signals.update_sizes.query``), with the runner's
  as_of and without the task's own event. Past moves of other events only: no price of the target in any mode.
* ``kalshi_tool``: the same tool and run file as B (``kalshi_tool.run_tool`` with the run's ``Policy``): in hidden_price and
  stale_anchor mode no open-market price at all, the target's family refused (twins included), nothing after as_of.
* ``news_search``: there is no key-free web search that may be used without an account or an API key and within the site's
  terms (Google, Bing and DuckDuckGo forbid automated queries or need a key). So G0 gets the FROZEN news-search over the GKG
  corpus (branch news-corpus, package ``implied.news``), run as a subprocess from its own source tree (no code is copied). It
  returns only documents first seen strictly before as_of (titles and URLs, no body text) and only for past as-ofs. Coverage:
  5-day windows around fixed dates from 2026-01-06, ending 2026-11-27. Hits on the deny list are dropped here.
* ``fetch_url`` (``local.fetch_url``): the page text; the deny list is checked on the URL and on every redirect.
* ``python_calc``, ``update_math``: arithmetic (B has Python for this).

Every call is logged by ``local.LocalBackend`` in the frontier transcript format (news_search as WebSearch with a ``Links:``
line, fetch_url as WebFetch), so the tool log, the retrieval log, L1 and the leak scanner read it unchanged.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from ..signals import update_sizes
from ..signals.base_rate import CATEGORIES, BaseRateError, query
from .denylist import denied_by

__all__ = ["NEWS_SRC", "NEWS_SEARCH_RULE", "NEWS_COVERAGE", "NewsSearch", "answer_news", "base_rate_tool", "news_coverage", "tool_specs",
           "parse_tool_calls", "skill_news_search", "update_sizes_tool"]

_AUTHOR_SRC = Path(r"E:\priced-in-pc\priced-in-ccnews\src")  # the news code of the author's frozen index
NEWS_SRC = _AUTHOR_SRC if _AUTHOR_SRC.is_dir() else Path(__file__).resolve().parents[3]  # elsewhere: this checkout's own
# The /forecast skill (21 Dec 2026, D-96.4) runs this checkout's search and keeps the newest candidates; the preregistered pilot
# keeps the old order. Both are the same below 400,000 candidates.
OWN_SRC = Path(__file__).resolve().parents[3]
NEWS_SEARCH_RULE = "newest-first candidates over 400,000 (skill change of 21 Dec 2026; before: the oldest)"
NEWS_COVERAGE = "5-day windows around fixed dates from 2026-01-06 to 2026-11-27 (GKG headlines and URLs, no body text)"
NEWS_K = 8


def news_coverage(snapshot_id: Optional[str] = None) -> str:
    """What the run's news index covers, as the tool text says it: the frozen index, or that plus a refreshed snapshot's days
    (``snapshot.json``). Before runner-v0.12 every run was told that the news ends on 2026-11-27."""
    if not snapshot_id:
        return NEWS_COVERAGE
    from ...news.snapshot import meta_path
    try:
        m = json.loads(meta_path(snapshot_id).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return f"news snapshot {snapshot_id} (GKG headlines and URLs, no body text)"
    if not (m.get("covered_from") and m.get("covered_until")):
        return NEWS_COVERAGE
    return ("5-day windows around fixed dates from 2026-01-06 to 2026-11-27, then every day from "
            f"{m['covered_from'][:10]} to {m['covered_until']} (GKG headlines and URLs, no body text)")


DENIED_MODES = ("hidden_price", "stale_anchor")


def _utc(s: str) -> datetime:
    return datetime.fromisoformat(str(s).replace("Z", "+00:00")).astimezone(timezone.utc)


# ------------------------------------------------------------------ base rate
def base_rate_argv(args: dict, task: dict) -> list[str]:
    """The CLI arguments of one call: the model's question, horizon, category and series; the runner's as_of and own event."""
    argv = [str(args.get("question") or ""), "--horizon-days", str(args.get("horizon_days"))]
    if args.get("category"):
        argv += ["--category", str(args["category"])]
    if args.get("series"):
        argv += ["--series", str(args["series"])]
    if args.get("open_price") is not None:
        argv += ["--open-price", str(args["open_price"])]
    own = [str(task["event_ticker"])] if task.get("event_ticker") else []
    for e in own + [str(e) for e in task.get("denied_events") or [] if str(e) not in own]:
        argv += ["--exclude-event", e]
    return argv + ["--as-of", str(task["as_of"])]


def base_rate_tool(args: dict, task: dict, table=None) -> tuple[dict, str, bool]:
    """(input for the log, result text, is_error). The input carries the equivalent command line."""
    argv = base_rate_argv(args, task)
    log_in = {**args, "command": "python -m implied.method base-rate " + " ".join(shlex.quote(a) for a in argv)}
    if args.get("open_price") is not None and task.get("mode") in DENIED_MODES:
        return log_in, json.dumps({"error": {"code": "refused", "message": f"open_price is not allowed in {task['mode']} "
                                             "mode (it is the target's price); ask without it"}}), True
    try:
        horizon = float(args.get("horizon_days"))
        out = query(str(args.get("question") or ""), args.get("category") or None, horizon,
                    None if args.get("open_price") is None else float(args["open_price"]), args.get("series") or None,
                    [argv[i + 1] for i, a in enumerate(argv) if a == "--exclude-event"], task["as_of"], table)
    except BaseRateError as e:
        return log_in, json.dumps({"error": {"code": e.code, "message": str(e), **e.extra}}), True
    except (TypeError, ValueError) as e:
        return log_in, json.dumps({"error": {"code": "bad_arguments", "message": str(e)[:300]}}), True
    keep = ("as_of", "matched", "p0", "n", "n_yes", "n_events", "frequency", "ci95", "p0_event_weighted",
            "frequency_event_weighted", "ci95_event_weighted", "data_through", "excluded_events", "query", "query_hash",
            "base_rate", "warnings")
    small = {k: out[k] for k in keep if k in out}
    small["fallback_chain"] = [{k: c.get(k) for k in ("class", "status", "n", "n_events")} for c in out.get("fallback_chain", [])]
    return log_in, json.dumps(small, ensure_ascii=False), False


def update_sizes_tool(args: dict, task: dict, table=None) -> tuple[str, bool]:
    """(result text, is_error). The runner sets as_of and leaves out the task's own event and the denied ones."""
    own = [str(e) for e in [task.get("event_ticker"), *(task.get("denied_events") or [])] if e]
    args = dict(args)
    asked = args.pop("as_of", None)
    try:
        if asked not in (None, "") and _utc(asked) != _utc(task["as_of"]):
            return f"error: the runner sets as_of ({task['as_of']}); leave it out", True
    except (TypeError, ValueError):
        return f"error: the runner sets as_of ({task['as_of']}); leave it out", True
    unknown = sorted(set(args) - {"series", "release"})
    if unknown:                                                  # the same answer as B's server gives
        return f"error: unknown argument(s) {unknown}; use ['release', 'series']", True
    try:
        out = update_sizes.query(args.get("series") or None, args.get("release") or None, task["as_of"], own, table)
    except (update_sizes.UpdateSizeError, BaseRateError) as e:
        return json.dumps({"error": {"code": e.code, "message": str(e)}}), True
    return json.dumps(out, ensure_ascii=False), False


# ------------------------------------------------------------------ news search
class NewsSearch:
    """The frozen GKG news search as a subprocess: ``python -m implied.news search <query> --as-of <as_of> --key-terms``.

    Call with the task's as_of (the model never sets it). Refuses an as_of in the future (past as-ofs only) and drops, as a
    second check, any hit whose ``first_seen`` is not strictly before as_of (``leak_drops`` counts them)."""

    wants_as_of = True

    def __init__(self, src=NEWS_SRC, python: Optional[str] = None, index: Optional[str] = None, k: int = NEWS_K,
                 timeout: float = 300, now=None, order: Optional[str] = None):
        self.src, self.python, self.index, self.k, self.timeout = Path(src), python or sys.executable, index, int(k), timeout
        self.now = now or (lambda: datetime.now(timezone.utc))
        self.order = order  # None: the news code's own rule (older checkouts have no --order)
        self.leak_drops = 0

    def name(self) -> str:
        return f"news-corpus:{self.src}"

    def argv(self, q: str, as_of: str) -> list[str]:
        return [self.python, "-m", "implied.news", "search", q, "--as-of", as_of, "-k", str(self.k), "--key-terms",
                *(["--index", str(self.index)] if self.index else []), *(["--order", self.order] if self.order else [])]

    def __call__(self, q: str, as_of: Optional[str] = None) -> list[dict]:
        if not as_of:
            raise RuntimeError("news_search needs the run's as_of")
        when = _utc(as_of)
        if when >= self.now():
            raise RuntimeError("news_search covers past as-ofs only")
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONHOME",)}
        env.update(PYTHONPATH=str(self.src), CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8", PYTHONUTF8="1",
                   PYTHONDONTWRITEBYTECODE="1")
        p = subprocess.run(self.argv(q, when.strftime("%Y-%m-%dT%H:%M:%SZ")), capture_output=True, env=env,
                           timeout=self.timeout, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if p.returncode != 0:
            raise RuntimeError(f"news search failed: {p.stderr.decode('utf-8', 'replace')[-300:]}")
        hits = []
        for h in json.loads(p.stdout.decode("utf-8", "replace")).get("hits", []):
            if not h.get("first_seen") or _utc(h["first_seen"]) >= when:
                self.leak_drops += 1
                continue
            hits.append({"url": h["url"], "title": h.get("title"),
                         "snippet": f"{h.get('title') or ''} ({h.get('domain')}, first seen {h['first_seen']})"})
        return hits


def skill_news_search(index: Optional[str] = None) -> NewsSearch:
    """The news search of the /forecast skill: this checkout's code, the newest candidates first (``NEWS_SEARCH_RULE``)."""
    return NewsSearch(OWN_SRC, index=index, order="newest_first")


def answer_news(hits: list, mode: str) -> str:
    """The text of one news search, the same in every arm: a ``Links: [...]`` line, then one snippet per hit. Hits on the mode's
    deny list are dropped."""
    keep = [h for h in hits if not denied_by(h["url"], mode)]
    links = "Links: " + json.dumps([{"title": h.get("title"), "url": h["url"]} for h in keep], ensure_ascii=False)
    return links + "\n\n" + "\n".join(f"- {h.get('snippet') or ''}" for h in keep)


# ------------------------------------------------------------------ specs for ollama's tools field
def _fn(name: str, description: str, props: dict, required: list) -> dict:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": props, "required": required}}}


def tool_specs(mode: str, news: bool, max_calls: int, arm: str = "comparison", coverage: Optional[str] = None) -> list[dict]:
    """The native tools of one run: arms.tools_for(arm) mapped to G0's names (D-88.1: the comparison arm has no fetch_url).
    B's tool server offers ``news_search`` and ``base_rate`` from these same specs."""
    from .arms import LOCAL, tools_for
    allowed = {n for t in tools_for(arm) for n in LOCAL[t]}
    out = [x for x in _all_specs(mode, news, max_calls, coverage or NEWS_COVERAGE) if x["function"]["name"] in allowed]
    if "fetch_url" not in allowed:  # no wording that points at a tool the arm does not have (D-88.1)
        for x in out:
            f = x["function"]
            f["description"] = f["description"].replace(" Open a hit with fetch_url to read it.", "")
    return out


def _all_specs(mode: str, news: bool, max_calls: int, coverage: str) -> list[dict]:
    price_ok = mode not in DENIED_MODES
    br_props = {"question": {"type": "string", "description": "the question, in short"},
                "horizon_days": {"type": "number", "description": "days from as_of to the question's deadline"},
                "category": {"type": "string", "enum": list(CATEGORIES)},
                "series": {"type": "string", "description": "optional Kalshi series ticker (the part before the first '-')"}}
    if price_ok:
        br_props["open_price"] = {"type": "number", "description": "price about 24 h after the market opened"}
    specs = [
        _fn("base_rate", "Base rate from thousands of resolved prediction markets settled before as_of (the target's own event "
            "is removed automatically). Returns p0, n, n_yes, n_events and a ready `base_rate` block for the record.",
            br_props, ["question", "horizon_days"]),
        _fn("kalshi_tool", f"Read-only Kalshi lookups, nothing newer than as_of, at most {max_calls} calls. argv examples: "
            "[\"search\", \"shutdown\"], [\"markets\", \"--series\", \"KXFED\", \"--status\", \"settled\"], [\"market\", "
            "\"TICKER\"], [\"event\", \"EVENT\"], [\"candlesticks\", \"TICKER\", \"--days\", \"30\"]" + (
                "" if price_ok else ". Prices only of markets settled by as_of; the target's family is refused"),
            {"argv": {"type": "array", "items": {"type": "string"}}}, ["argv"]),
        _fn("fetch_url", "The text of one public web page (it states the page's date if known).",
            {"url": {"type": "string"}}, ["url"]),
        _fn("python_calc", "Arithmetic only: numbers, names, + - * / ** and log, exp, sqrt, logit, expit, sum. One assignment "
            "or expression per line; the last line's value is returned.", {"code": {"type": "string"}}, ["code"]),
        _fn("update_math", "The Step 5 numbers for `updates`: prior and the log likelihood ratios of the enabled evidence.",
            {"prior": {"type": "number"}, "log_lrs": {"type": "array", "items": {"type": "number"}}}, ["prior", "log_lrs"]),
    ]
    specs.insert(1, _fn("update_sizes", "How far Kalshi prices moved, in log-odds, on past days of a US CPI report, a US jobs report or a "
                        "Fed decision, against ordinary weekdays. A scale for |log_lr| when the evidence is such a release; it gives no "
                        "direction and no base rate.",
                        {"series": {"type": "string", "description": "optional Kalshi series ticker, e.g. KXFED (the part before the first '-')"},
                         "release": {"type": "string", "enum": list(update_sizes.RELEASES)}}, []))
    if news:
        specs.insert(1, _fn("news_search", "Search a frozen news index (headlines and URLs only, all first seen before as_of; "
                            f"coverage: {coverage}). Open a hit with fetch_url to read it.",
                            {"query": {"type": "string", "description": "a few key words"}}, ["query"]))
    return specs


def parse_tool_calls(message: dict) -> list[tuple[str, dict]]:
    """(name, arguments) of each native tool call in an ollama ``message`` (arguments may come as a JSON string)."""
    out = []
    for c in (message or {}).get("tool_calls") or []:
        f = (c or {}).get("function") or {}
        args = f.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {"_unparsed": args}
        out.append((str(f.get("name") or ""), args if isinstance(args, dict) else {}))
    return out
