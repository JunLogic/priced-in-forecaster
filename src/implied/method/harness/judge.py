"""Step E, the only model step: given the pack's model view, choose items and give each a log_lr and a reason.

One strict JSON schema (``JUDGEMENT_SCHEMA``) for every model, so a small local model can fill it with ollama's
structured output (``format``). The model never types a number code computed: for a market item it either accepts the
code default (``accept_default: true``; the runner fills the number) or overrides it with its own log_lr and a reason.
``validate`` checks a judgement against the pack; one repair retry is allowed on failure.

Backends:

* ``ClaudeJudge``: one headless ``claude -p`` (the frontier runner's environment: no keys, safe mode, no settings, the
  deny rules of ``runners.denylist``). ``news="web"``: WebSearch on (the live arm; it may add ``web_items``);
  ``news="gkg"``: Bash limited to ``python -m implied.method run-tool news-search`` (the frozen GKG index, the run file
  sets as_of); ``news="none"``: no tools.
* local models: ``harness.local.OllamaJudge`` (branch forecast-local, Prompt 75).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Optional

__all__ = ["PROMPT_VERSION", "JUDGEMENT_SCHEMA", "prompt_for", "validate", "parse_json", "ClaudeJudge",
           "PLAIN_SCHEMA", "plain_prompt", "MAX_ABS_LOG_LR"]

PROMPT_VERSION = "judge-v3"  # v2 (before any benchmark run): context items, search first, one-source cap; v3: bounds (D-92.5)
MAX_ABS_LOG_LR = 3.0
MAX_TOOL_CALLS = 2
MAX_WEB_ITEMS = 6

_ITEM = {"type": "object", "additionalProperties": False, "required": ["id", "use", "accept_default", "log_lr", "reason"],
         "properties": {"id": {"type": "string"}, "use": {"type": "boolean"}, "accept_default": {"type": "boolean"},
                        "log_lr": {"type": "number"}, "reason": {"type": "string"}}}
_WEB = {"type": "object", "additionalProperties": False,
        "required": ["claim", "source_url", "published_at", "log_lr", "reason"],
        "properties": {"claim": {"type": "string"}, "source_url": {"type": "string"},
                       "published_at": {"type": "string"}, "log_lr": {"type": "number"}, "reason": {"type": "string"}}}
JUDGEMENT_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["items", "summary"],
                    "properties": {"items": {"type": "array", "items": _ITEM},
                                   "web_items": {"type": "array", "items": _WEB, "maxItems": MAX_WEB_ITEMS},
                                   "summary": {"type": "string"}}}
PLAIN_SCHEMA = {"type": "object", "required": ["q"], "properties": {"q": {"type": "number"}}}

RULES = """Rules:
- log_lr = ln(P(evidence | YES) / P(evidence | NO)). Positive raises the probability, negative lowers it. Size guide: \
0.1 weak, 0.4 moderate, 0.7 strong, 1.1 very strong; a single news headline is rarely above 0.3.
- market_implied items carry a code-computed default_log_lr (from what the related prices imply for THIS question). \
Set accept_default true to use it (the runner fills the number; write log_lr 0). Set accept_default false only to \
override it, with your own log_lr and a reason. Never copy a number from the list into log_lr.
- market_context items are prices of RELATED questions with no implied number (their default is 0, so accepting it \
changes nothing). To use one, set accept_default false and give your own log_lr: how much does that price tell you \
about THIS question? Related prices are often the strongest evidence you have; do not ignore them.
- News items: set use true only if the headline is relevant and informative; give your own log_lr and a one-line reason. \
accept_default is ignored for news (write false).
- One source rarely justifies |log_lr| above 1. If your items move the log-odds by more than 1 in total, at least two \
independent sources (different sites, or market items plus a news site) must push that way, or the record fails.
- Some market_implied items give hard bounds: what the related prices allow for THIS question without arbitrage. If your \
items put the probability outside a bound, the record fails, unless one item you sized yourself gives the reason and \
contains the words "outside the bound".
- Do not double count: one underlying fact reported twice is one item. Items you do not list are not used.
- Everything is as of {as_of}. Ignore anything you know about events after that time.
- Answer with ONE JSON object and nothing else: {{"items": [{{"id", "use", "accept_default", "log_lr", "reason"}}, ...], \
{web}"summary": "<one sentence>"}}"""

WEB_RULES = """- Search first: run 2 to 6 WebSearch queries for the latest dated news on this question (published before \
{as_of}) before you answer. Prediction-market, \
betting and forecast-aggregator sites are OFF-LIMITS (Kalshi, Polymarket, PredictIt, Manifold, Metaculus, Good Judgment, \
sportsbooks, odds pages): never search for or use them. Add what you find as web_items (claim, source_url = a URL from \
your search results, published_at = YYYY-MM-DD or a full UTC time, log_lr, reason)."""

GKG_RULES = """- Search first: run 1 to {n} news searches over a frozen headline index with: {cmd} "<key words>". Hits \
are headlines and URLs; report a useful one with web_items (claim = the headline, source_url, published_at = its first \
seen time, log_lr, reason)."""


def prompt_for(view: dict, news: str = "none", tool_cmd: Optional[str] = None) -> str:
    """The fixed Step-E prompt: short, the same for every model (PROMPT_VERSION)."""
    extra = ""
    web = ""
    if news == "web":
        extra, web = WEB_RULES.format(as_of=view["as_of"]) + "\n", '"web_items": [...], '
    elif news == "gkg" and tool_cmd:
        extra, web = GKG_RULES.format(n=MAX_TOOL_CALLS, cmd=tool_cmd) + "\n", '"web_items": [...], '
    head = ("You are the judgement step of a forecasting pipeline. Code has already done the rest: it found the prior "
            "from resolved markets, related market prices, and news. Your only job: decide which evidence items count, "
            "and how strongly. Code then computes the final probability from your choices.\n\n")
    body = "Forecast input (JSON):\n" + json.dumps(view, ensure_ascii=False, indent=1) + "\n\n"
    return head + body + extra + RULES.format(as_of=view["as_of"], web=web)


def plain_prompt(question: dict, as_of: str) -> str:
    """The P arm's minimal prompt (a stand-in for the public forecasting skills)."""
    return (f"Estimate the probability that the following resolves YES. It is now {as_of}; use only information "
            f"published before then.\nQuestion: {question['text']}\nResolution criteria: {question['resolution_criteria']}\n"
            f"Deadline: {question['deadline']}\n"
            "You may use WebSearch. Prediction-market, betting and forecast-aggregator sites (Kalshi, Polymarket, "
            "PredictIt, Manifold, Metaculus, Good Judgment, sportsbooks) are off-limits: do not search for or use them.\n"
            'Reply with JSON only: {"q": <probability between 0 and 1>}')


# ------------------------------------------------------------------ parsing and validation
def parse_json(text: str) -> Optional[dict]:
    """The last top-level JSON object in a reply (fenced or bare)."""
    if not text:
        return None
    s = text.strip()
    m = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.S)
    for cand in reversed(m):
        try:
            return json.loads(cand)
        except ValueError:
            pass
    try:
        d = json.loads(s)
        return d if isinstance(d, dict) else None
    except ValueError:
        pass
    depth, start, last = 0, None, None
    for i, ch in enumerate(s):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                last = s[start:i + 1]
    if last:
        try:
            return json.loads(last)
        except ValueError:
            return None
    return None


def validate(j, pack: dict, allow_web: bool) -> list[str]:
    """Problems with a judgement (empty = valid)."""
    errs = []
    if not isinstance(j, dict):
        return ["the reply is not one JSON object"]
    known = {x["id"]: x for x in pack["market"]["items"]} | {x["id"]: x for x in pack["news"]["items"]}
    items = j.get("items")
    if not isinstance(items, list):
        return ["'items' must be a list"]
    seen = set()
    for it in items:
        if not isinstance(it, dict):
            errs.append("every entry of 'items' must be an object")
            continue
        i = it.get("id")
        if i not in known:
            errs.append(f"unknown item id {i!r} (use only the ids of the evidence list)")
            continue
        if i in seen:
            errs.append(f"item {i} listed twice")
        seen.add(i)
        if not isinstance(it.get("use"), bool):
            errs.append(f"{i}: 'use' must be true or false")
        lr = it.get("log_lr")
        if not isinstance(lr, (int, float)) or isinstance(lr, bool) or lr != lr:
            errs.append(f"{i}: 'log_lr' must be a number")
        elif abs(lr) > MAX_ABS_LOG_LR:
            errs.append(f"{i}: |log_lr| {lr} is above {MAX_ABS_LOG_LR}")
        if it.get("use") and not str(it.get("reason") or "").strip():
            errs.append(f"{i}: a used item needs a reason")
        if it.get("use") and known[i]["kind"].startswith("market") and it.get("accept_default") is False \
                and not str(it.get("reason") or "").strip():
            errs.append(f"{i}: an override needs a reason")
    web = j.get("web_items") or []
    if web and not allow_web:
        errs.append("web_items are not allowed in this run (no search tool)")
    if not isinstance(web, list):
        errs.append("'web_items' must be a list")
        web = []
    for k, w in enumerate(web[:MAX_WEB_ITEMS + 1]):
        if not isinstance(w, dict):
            errs.append(f"web_items[{k}] must be an object")
            continue
        if not re.match(r"^https?://", str(w.get("source_url") or "")):
            errs.append(f"web_items[{k}]: source_url must be an http(s) URL")
        if not re.match(r"^\d{4}-\d{2}-\d{2}", str(w.get("published_at") or "")):
            errs.append(f"web_items[{k}]: published_at must start with YYYY-MM-DD")
        lr = w.get("log_lr")
        if not isinstance(lr, (int, float)) or isinstance(lr, bool) or abs(lr) > MAX_ABS_LOG_LR:
            errs.append(f"web_items[{k}]: log_lr must be a number with |log_lr| <= {MAX_ABS_LOG_LR}")
        if not str(w.get("claim") or "").strip():
            errs.append(f"web_items[{k}]: claim is empty")
    if len(web) > MAX_WEB_ITEMS:
        errs.append(f"at most {MAX_WEB_ITEMS} web_items")
    return errs


def repair_prompt(errors: list) -> str:
    return ("Your answer did not pass the checks:\n- " + "\n- ".join(errors[:12]) +
            "\nReply again with ONE corrected JSON object only, same format.")


# ------------------------------------------------------------------ Claude (headless)
class ClaudeJudge:
    """Step E by ``claude -p``. ``run(prompt, run_dir, news, as_of, event)`` -> result dict."""

    def __init__(self, model: str = "sonnet", exe=None, python: Optional[str] = None, max_turns: int = 20,
                 timeout_s: float = 900):
        from ...confirm import frozen
        self.model, self.max_turns, self.timeout_s = model, int(max_turns), float(timeout_s)
        self.exe = list(exe) if isinstance(exe, (list, tuple)) else [str(exe or frozen.CLAUDE)]
        self.python = Path(python or sys.executable).as_posix()

    def tool_cmd(self) -> str:
        return f"{self.python} -m implied.method run-tool news-search"

    def argv(self, news: str, mode: str, schema: Optional[dict] = None) -> list:
        from ..runners.frontier import CHILD_SETTINGS
        from ..runners.denylist import claude_rules
        if news == "web":
            tools, allow = ["WebSearch"], ["WebSearch"]
        elif news == "web+pages":  # harness-v0.4: it also opens pages (denied sites are blocked by ``claude_rules``)
            tools, allow = ["WebSearch", "WebFetch"], ["WebSearch", "WebFetch"]
        elif news == "gkg":
            tools, allow = ["Bash"], [f"Bash({self.python} -m implied.method run-tool news-search *)"]
        else:
            tools, allow = [], []
        return [*self.exe, "-p", "--model", self.model, "--output-format", "stream-json", "--verbose", "--safe-mode",
                "--setting-sources", "", "--settings", CHILD_SETTINGS, "--strict-mcp-config", "--disable-slash-commands",
                "--no-session-persistence", "--permission-mode", "default", "--permission-prompts", "none",
                "--max-turns", str(max(40, self.max_turns) if news == "web+pages" else self.max_turns), "--tools", ",".join(tools) if tools else "",
                *(["--json-schema", json.dumps(schema, separators=(",", ":"))] if schema else []),
                *(["--allowedTools", *allow] if allow else []), "--disallowedTools", *claude_rules(mode)]

    def run(self, prompt: str, run_dir: Path, news: str, mode: str, as_of: str, event: Optional[str] = None,
            tag: str = "", news_index: Optional[str] = None, schema: Optional[dict] = None) -> dict:
        from ..runners.frontier import child_env, kill_tree
        from ..runners.transcript import Transcript
        from ..runners.local_tools import NEWS_SRC
        from ...confirm import frozen
        from .pack import NEWS_INDEX
        run_dir = Path(run_dir)
        scratch = run_dir / "scratch"
        scratch.mkdir(parents=True, exist_ok=True)
        run_file = run_dir / "run_file.json"
        run_file.write_text(json.dumps({"mode": mode, "as_of": as_of, "event_ticker": event,
                                        "denied_events": [event] if event else [], "news_src": str(NEWS_SRC),
                                        "news_index": news_index or NEWS_INDEX}), encoding="utf-8")
        (run_dir / f"prompt{tag}.txt").write_text(prompt, encoding="utf-8")
        tpath = run_dir / f"transcript{tag}.jsonl"
        argv = self.argv(news, mode, schema) if schema else self.argv(news, mode)  # schema: harness-v0.4 only
        (run_dir / f"command{tag}.json").write_text(json.dumps({"argv": argv, "cwd": str(scratch)}, indent=1), encoding="utf-8")
        t0, live = time.time(), Transcript()
        flags = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)} if os.name == "nt" else {"start_new_session": True}
        with open(tpath, "wb") as out, open(run_dir / f"stderr{tag}.txt", "wb") as err:
            p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, cwd=str(scratch),
                                 env=child_env(self.python, run_file), **flags)

            def pump():
                for raw in p.stdout:
                    line = raw.decode("utf-8", "replace").rstrip("\r\n")
                    if line:
                        out.write(line.encode("utf-8") + b"\n")
                        out.flush()
                        live.feed(line)
            th = threading.Thread(target=pump, daemon=True)
            th.start()
            try:
                p.stdin.write(prompt.encode("utf-8"))
                p.stdin.close()
            except OSError:
                pass
            timed_out = False
            try:
                p.wait(self.timeout_s)
            except subprocess.TimeoutExpired:
                timed_out = True
                kill_tree(p)
            th.join(30)
        r = live.result or {}
        reply = str(r.get("result") or (live.texts[-1] if live.texts else ""))
        if schema and isinstance(r.get("structured_output"), dict):
            reply = json.dumps(r["structured_output"], ensure_ascii=False)
        rate = None
        try:
            for line in tpath.read_text(encoding="utf-8").split("\n"):
                if '"rate_limit_event"' in line:
                    rate = json.loads(line).get("rate_limit_info")
        except (OSError, ValueError):
            pass
        status = "timeout" if timed_out else ("ok" if live.result and not r.get("is_error") and p.returncode == 0 else
                                              ("limit" if frozen.is_limit(reply + " " + str(r.get("subtype"))) else "error"))
        if status == "ok" and not live.calls and len(reply) < 300 and frozen.is_limit(reply):
            status = "limit"
        return {"status": status, "reply": reply, "wall_s": round(time.time() - t0, 2), "exit": p.returncode,
                "num_turns": r.get("num_turns"), "model": live.model or self.model, "usage": r.get("usage"),
                "tool_log": live.tool_log(), "retrieval_log": live.retrieval_log(mode), "transcript": str(tpath),
                "rate_limit": rate, "subtype": r.get("subtype")}
