"""``python -m implied.method run-local``: the local arm (G0). Same tasks, prompt, record, files and checks as ``run``, with
a local chat server and a small JSON tool loop. ``--api openai``: any OpenAI-compatible endpoint (llama.cpp ``llama-server``,
vLLM). ``--api ollama``: ollama's own ``POST /api/chat``, the only ollama route that takes a context length per request.

``--tool-api native`` (the default with ``--api ollama``, runner-v0.5): the tools go in the request's ``tools`` field and the
model calls them with ``message.tool_calls`` (qwen3 supports this); the record comes back as JSON text. The tools are B's
(D-87.6, ``local_tools``): base_rate, kalshi_tool (same denied-mode rules), news_search (``--news-src``: the frozen GKG news
corpus, past as-ofs only; there is no key-free web search usable within a site's terms), fetch_url, python_calc, update_math.
``--tool-api json`` keeps the older loop below.

Each reply of the model is ONE JSON object: a tool call ``{"tool": "fetch_url", "args": {"url": "..."}}`` or the final
``{"record": {...}}``. The runner executes the tool and sends the result back, at most ``STEP_CAP`` replies. The transcript is
written in the same event shape as Claude Code's stream-json, so the tool log, the retrieval log and the leak scanner work
unchanged (``fetch_url`` is logged as WebFetch, ``web_search`` as WebSearch).

Settings are the research report's G0: non-thinking, temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5, 12 steps, an
n-gram loop detector, 16k context. With ``--api openai`` the SERVER sets the context length (llama-server ``-c 16384``); with
``--api ollama`` each request carries ``num_ctx``, and nothing on the server is changed. This client keeps its messages under
that budget by dropping the oldest tool results.
"""

from __future__ import annotations

import argparse
import ast
import html.parser
import http.client
import importlib
import ipaddress
import json
import math
import re
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable, Optional, Sequence

from ...confirm.runner import append_record
from ..arithmetic import expit, forecast_arithmetic, logit
from .batch import Backend, RunDir, utc_iso
from .denylist import denied_by
from .frontier import add_common, kalshi_help, run_cli
from .kalshi_tool import MAX_CALLS, Policy, run_tool
from .local_tools import NEWS_SRC, NewsSearch, answer_news, base_rate_tool, news_coverage, parse_tool_calls, tool_specs, update_sizes_tool
from .prompts import extract_json
from .transcript import parse_file

__all__ = ["APIS", "FORMATS", "TOOL_APIS", "SAMPLING", "STEP_CAP", "CONTEXT_TOKENS", "LocalBackend", "loops", "calc", "fetch_url",
           "stub_search", "main"]

SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}
STEP_CAP = 12
APIS, FORMATS, TOOL_APIS = ("openai", "ollama"), ("none", "json"), ("json", "native")
TOOLS_PER_REPLY = 4  # native tool calls run per reply; more are answered "not run"
CONTEXT_TOKENS = 16384
MAX_OUTPUT_TOKENS = 3072
CHARS_PER_TOKEN = 3.2  # conservative for English plus JSON
RESULT_CHARS = 5000
NGRAM, NGRAM_REPEATS, SAME_CALL = 12, 4, 3
MAX_BODY = 2_000_000
NO_TOOL_YET = ("Not yet: you called no tool, so nothing backs the numbers in this record. Look for counts with kalshi_tool (for "
               "example {\"tool\": \"kalshi_tool\", \"args\": {\"argv\": [\"search\", \"employment\"]}}) or compute with python_calc, "
               "then get the numbers for `updates` from update_math, then send the record.")
NO_TOOL_YET_NATIVE = ("Not yet: you called no tool, so nothing backs the numbers in this record. Call base_rate for the base "
                      "rate (p0 and n), look for evidence with the search and Kalshi tools, get the numbers for `updates` from "
                      "update_math, then send the record.")
UA = "implied-research/0.1 (read-only research agent)"


# ------------------------------------------------------------------ tools
def loops(text: str, n: int = NGRAM, repeats: int = NGRAM_REPEATS) -> bool:
    """True if some run of ``n`` words occurs ``repeats`` times or more: a small model stuck in a loop."""
    words, seen = text.split(), {}
    for i in range(len(words) - n + 1):
        g = tuple(words[i:i + n])
        seen[g] = seen.get(g, 0) + 1
        if seen[g] >= repeats:
            return True
    return False


_FUNCS = {"log": math.log, "ln": math.log, "log10": math.log10, "exp": math.exp, "sqrt": math.sqrt, "abs": abs, "min": min,
          "max": max, "sum": lambda *a: math.fsum(a[0] if len(a) == 1 and isinstance(a[0], list) else a), "round": round,
          "logit": logit, "expit": expit}


def calc(code: str):
    """Arithmetic only: numbers, names assigned on earlier lines, lists, + - * / // % **, and ``_FUNCS``. One assignment or
    expression per line; the value of the last line is returned. Anything else raises ValueError."""
    names: dict = {"pi": math.pi, "e": math.e}

    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.Name) and n.id in names:
            return names[n.id]
        if isinstance(n, (ast.List, ast.Tuple)):
            return [ev(x) for x in n.elts]
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            v = ev(n.operand)
            return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.BinOp):
            a, b = ev(n.left), ev(n.right)
            if isinstance(a, list) or isinstance(b, list):
                raise ValueError("no arithmetic on lists")
            if isinstance(n.op, ast.Pow):
                if abs(b) > 1000 or (isinstance(a, int) and abs(a) > 10**6 and abs(b) > 10):
                    raise ValueError("power too large")
                return a ** b
            ops = {ast.Add: lambda: a + b, ast.Sub: lambda: a - b, ast.Mult: lambda: a * b, ast.Div: lambda: a / b,
                   ast.FloorDiv: lambda: a // b, ast.Mod: lambda: a % b}
            if type(n.op) in ops:
                return ops[type(n.op)]()
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS and not n.keywords:
            return _FUNCS[n.func.id](*[ev(x) for x in n.args])
        raise ValueError(f"not allowed in python_calc: {ast.unparse(n)[:80]}")

    if len(code) > 4000:
        raise ValueError("too long")
    out = None
    try:
        body = ast.parse(code).body
    except SyntaxError as e:
        raise ValueError(f"syntax: {e.msg}") from None
    for s in body:
        if isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name):
            out = names[s.targets[0].id] = ev(s.value)
        elif isinstance(s, ast.Expr):
            v = s.value
            if isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id == "print" and not v.keywords:
                got = [ev(x) for x in v.args]
                out = got[0] if len(got) == 1 else got
            else:
                out = ev(v)
        else:
            raise ValueError(f"not allowed in python_calc: {ast.unparse(s)[:80]}")
    return out


class _Text(html.parser.HTMLParser):
    """Visible text plus the publication dates a page states in its metadata."""
    _SKIP, _META = {"script", "style", "noscript", "svg", "nav", "footer"}, {
        "article:published_time", "og:published_time", "datepublished", "date", "pubdate", "dc.date", "article:modified_time"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.dates, self.skip = [], [], 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in self._SKIP:
            self.skip += 1
        if tag == "meta" and str(a.get("property") or a.get("name") or a.get("itemprop") or "").lower() in self._META:
            self.dates.append(f"{a.get('property') or a.get('name') or a.get('itemprop')}={a.get('content')}")
        if tag == "time" and a.get("datetime"):
            self.dates.append(f"time={a['datetime']}")
        if tag in ("p", "br", "div", "li", "h1", "h2", "h3", "tr"):
            self.out.append("\n")
        elif tag in ("td", "th", "dt", "dd", "h4", "h5", "h6", "section", "article"):  # the cells of a row are not one word: "30 December 2025" and "130" were read as "2025130"
            self.out.append(" ")

    def handle_endtag(self, tag):
        if tag in self._SKIP and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip:
            self.out.append(data)


def _check_url(url: str, mode: str, allow_private: bool) -> None:
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise PermissionError("only http(s) URLs")
    why = denied_by(url, mode)
    if why:
        raise PermissionError(f"blocked: {why} is off limits in {mode} mode")
    if not allow_private:
        for info in socket.getaddrinfo(parts.hostname, None):
            if not ipaddress.ip_address(info[4][0].split("%")[0]).is_global:
                raise PermissionError("blocked: not a public address")


def fetch_url(url: str, mode: str, *, allow_private: bool = False, timeout: float = 30) -> str:
    """The text of a public page. The deny list is checked again on every redirect."""
    class Redirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            _check_url(newurl, mode, allow_private)
            return super().redirect_request(req, fp, code, msg, headers, newurl)

    _check_url(url, mode, allow_private)
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "text/html,text/plain,application/json"})
    with urllib.request.build_opener(Redirect).open(req, timeout=timeout) as r:
        kind, body = r.headers.get("Content-Type", ""), r.read(MAX_BODY)
        last_modified = r.headers.get("Last-Modified")
    text = body.decode(re.search(r"charset=([\w-]+)", kind or "").group(1) if "charset=" in kind else "utf-8", "replace")
    dates = [f"Last-Modified={last_modified}"] if last_modified else []
    if "html" in kind or text.lstrip()[:1] == "<":
        p = _Text()
        p.feed(text)
        text, dates = re.sub(r"[ \t]+", " ", "".join(p.out)), p.dates[:6] + dates
        text = re.sub(r"\s*\n\s*", "\n", text).strip()
    return (f"[dates stated by the page: {'; '.join(dates)}]\n" if dates else "[no date stated by the page]\n") + text


def stub_search(query: str) -> list[dict]:
    """The default search tool: none. Give ``--search module:function`` (query -> [{url, title, snippet}])."""
    raise RuntimeError("no search backend is configured in this run; use kalshi_tool and fetch_url on sites you know")


# ------------------------------------------------------------------ the backend
class LocalBackend(Backend):
    def __init__(self, model: str, base_url: str, *, search: Callable = stub_search, step_cap: int = STEP_CAP,
                 timeout_s: float = 1200, seed: int = 0, context_tokens: int = CONTEXT_TOKENS, allow_private: bool = False,
                 kalshi_fetch=None, search_name: str = "stub", api: str = "openai", fmt: str = "none",
                 tool_api: str = "json", base_rate_table=None, arm: str = "comparison", news_snapshot: Optional[dict] = None,
                 snapshot_ref: Optional[dict] = None):
        if api not in APIS or fmt not in FORMATS or tool_api not in TOOL_APIS:
            raise ValueError(f"api {api!r} / format {fmt!r} / tool api {tool_api!r}: use {APIS}, {FORMATS} and {TOOL_APIS}")
        if tool_api == "native" and api != "ollama":
            raise ValueError("--tool-api native needs --api ollama (its /api/chat takes a tools list)")
        if arm == "comparison" and search is not stub_search and type(search) is not NewsSearch:
            raise ValueError("the comparison arm requires the frozen NewsSearch provider")
        self.tool_api, self.base_rate_table = tool_api, base_rate_table
        self.arm, self.news_snapshot = arm, news_snapshot  # D-88.1: tools from arms.tools_for(arm) (native tool API)
        self.snapshot_ref = snapshot_ref
        self.coverage = news_coverage((snapshot_ref or {}).get("id"))
        if tool_api == "native" and fmt == "json":
            fmt = "none"  # a forced JSON format and native tool calls do not mix
        self.model, self.runner_id = model, f"local:{model}"
        self.api, self.format = api, fmt
        base = base_url.rstrip("/")
        self.base_url = base.removesuffix("/v1") if api == "ollama" else base
        self.endpoint = self.base_url + ("/api/chat" if api == "ollama" else "/chat/completions")
        self.search, self.step_cap = search, int(step_cap)
        self.timeout_s, self.seed, self.context_tokens = float(timeout_s), int(seed), int(context_tokens)
        self.allow_private, self.kalshi_fetch, self.search_name = allow_private, kalshi_fetch, search_name

    def config(self) -> dict:
        return {"client": "ollama-native" if self.api == "ollama" else "openai-compatible", "format": self.format,
                "sampling": SAMPLING, "thinking": False, "step_cap": self.step_cap,
                "context_tokens": self.context_tokens, "max_output_tokens": MAX_OUTPUT_TOKENS, "seed": self.seed,
                "timeout_s": self.timeout_s, "search": self.search_name, "loop_detector": [NGRAM, NGRAM_REPEATS, SAME_CALL],
                "tool_api": self.tool_api, "tools": self.tool_names("hidden_price"), "arm": self.arm,
                "news_snapshot": self.snapshot_ref}

    def tool_names(self, mode: str) -> list:
        if self.tool_api == "native":
            return [t["function"]["name"] for t in tool_specs(mode, self.search is not stub_search, MAX_CALLS, self.arm)]
        names = [*([] if self.search is stub_search else ["web_search"]), "fetch_url", "kalshi_tool", "base_rate", "update_sizes",
                 "python_calc", "update_math"]
        return [n for n in names if n in self.allowed_names()]

    def allowed_names(self) -> set:
        """The tool names this backend may RUN: arms.tools_for(self.arm) mapped to G0's names (D-88.1). ``_tool`` refuses any
        other name, whatever the model replies, so the comparison arm can never fetch a live page or run a live search."""
        from .arms import LOCAL, tools_for
        return {n for t in tools_for(self.arm) for n in LOCAL[t]}

    def offered_tools(self, mode: str = "hidden_price") -> set:
        """The abstract tools (arms.py) this backend offers, read back from its native tool names."""
        from .arms import LOCAL
        names = set(self.tool_names(mode))
        return {t for t, xs in LOCAL.items() if all(x in names for x in xs)}

    def record_note(self) -> dict:
        c = self.config()
        from .arms import ARM_LABEL
        return {"local": {k: c[k] for k in ("client", "format", "sampling", "thinking", "context_tokens", "seed", "search",
                                            "tool_api")}, "arm": ARM_LABEL.get(self.arm, self.arm),
                "news_index": self.news_snapshot, "news_snapshot": self.snapshot_ref}

    def output_path(self, rd: RunDir) -> str:
        return "your final reply, as {\"record\": {...}}"

    def tools_section(self, task: dict) -> str:
        return self._native_section(task) if self.tool_api == "native" else self._json_section(task)

    def _native_section(self, task: dict) -> str:
        news = self.search is not stub_search
        fetch = "fetch_url" in self.allowed_names()
        return "\n".join([
            "## Tools in this run (these replace WebSearch, WebFetch, Bash and the output file named in the skill)",
            "Call the tools through the tool interface: base_rate (p0 and n from resolved markets; use it for Step 2), update_sizes (optional: "
            "how far prices moved on past CPI, jobs and Fed days), "
            + ("news_search (a frozen news index: headlines and URLs first seen before as_of; " + self.coverage + "), "
               if news else "") + ("fetch_url (open a page), " if fetch else "")
            + "kalshi_tool, python_calc, update_math (the numbers for `updates`).",
            *([] if news else ["There is NO web search in this run."
                               + (" Open a page only if you know its address." if fetch else "")]),
            ("Cite in `evidence` only pages you opened with fetch_url or saw in a news_search result"
             if fetch else "Cite in `evidence` only pages you saw in a news_search result (there is no page fetch in this run)")
            + "; if you have none, `evidence` "
            "is []: never invent a source, a count or a date. Take `base_rate` from a base_rate result (it gives a ready block).",
            f"You have {self.step_cap} replies in total, the record included. When you are done, reply with ONLY the finished "
            "record as one JSON object {\"record\": { ...all fields of the template... }} and no tool call.",
            kalshi_help("argv of kalshi_tool:", task["mode"])])

    def _json_section(self, task: dict) -> str:
        allowed = self.allowed_names()
        no_search = self.search is stub_search or "web_search" not in allowed
        fetch = "fetch_url" in allowed
        return "\n".join([
            "## Tools in this run (these replace WebSearch, WebFetch, Bash and the output file named in the skill)",
            "Every reply must be exactly ONE JSON object and nothing else. Either a tool call:",
            *([] if no_search else ['  {"tool": "web_search", "args": {"query": "..."}}']),
            *(['  {"tool": "fetch_url", "args": {"url": "https://..."}}   (the text of a page; it states the page\'s date if known)']
              if fetch else []),
            '  {"tool": "kalshi_tool", "args": {"argv": ["search", "shutdown"]}}',
            '  {"tool": "base_rate", "args": {"question": "...", "horizon_days": 30, "category": "politics"}}   (p0 and n from '
            'resolved markets; optional "series")',
            '  {"tool": "update_sizes", "args": {"series": "KXFED", "release": "cpi"}}   (how far prices moved on past release days)',
            '  {"tool": "python_calc", "args": {"code": "(3 + 1) / (40 + 2)"}}   (arithmetic only; log, exp, logit, expit, sum)',
            '  {"tool": "update_math", "args": {"prior": 0.2, "log_lrs": [0.7, -0.3]}}   (returns the numbers for `updates`)',
            'or the finished record: {"record": { ...all fields of the template... }}',
            *(["There is NO web search in this run. Use the rules text, base-rate arithmetic and kalshi_tool"
               + ("; open a page only if you know its address" if fetch else "; there is no page fetch either")
               + ". If you opened no page, `evidence` is []: never invent a source or a date."] if no_search else []),
            f"You have {self.step_cap} replies in total, the record included. Use `update_math` for Step 5.",
            "`n` is the number of cases you counted in a tool result. If you found none, write n 1 and source \"judgement, no data\", "
            "and say so in `computation`. p0 must be the number your `computation` gives.",
            kalshi_help("argv of kalshi_tool:", task["mode"])])

    def command(self, rd: RunDir) -> dict:
        return {"endpoint": self.endpoint, "request": self._body([], self._specs(rd.task["mode"])), "stdin": "prompt.txt",
                "cwd": str(rd.scratch)}

    def _specs(self, mode: str) -> Optional[list]:
        return tool_specs(mode, self.search is not stub_search, MAX_CALLS, self.arm, self.coverage) if self.tool_api == "native" else None

    def _body(self, messages: list, tools: Optional[list] = None) -> dict:
        if self.api == "ollama":  # truncate/shift off: a prompt over num_ctx is an error, never a silently shortened prompt
            return {"model": self.model, "messages": messages, "stream": False, "think": False, "truncate": False, "shift": False,
                    **({"format": "json"} if self.format == "json" else {}), **({"tools": tools} if tools else {}),
                    "options": {"num_ctx": self.context_tokens, **SAMPLING, "num_predict": MAX_OUTPUT_TOKENS, "seed": self.seed}}
        return {"model": self.model, "messages": messages, **SAMPLING, "max_tokens": MAX_OUTPUT_TOKENS, "seed": self.seed,
                **({"response_format": {"type": "json_object"}} if self.format == "json" else {}),
                "stream": False, "chat_template_kwargs": {"enable_thinking": False}}

    def _chat(self, messages: list, timeout: float, tools: Optional[list] = None) -> tuple[str, dict, dict]:
        """(reply text, {input, output, done_reason, wall_s}, the raw message)."""
        t0 = time.time()
        req = urllib.request.Request(self.endpoint, method="POST", data=json.dumps(self._body(messages, tools)).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout) as r:
                d = json.loads(r.read())
        except urllib.error.HTTPError as e:  # the server says why in the body
            raise OSError(f"HTTP {e.code}: {e.read()[:300].decode('utf-8', 'replace')}") from None
        if self.api == "ollama":
            message, reason, n_in, n_out = d.get("message"), d.get("done_reason"), d.get("prompt_eval_count"), d.get("eval_count")
        else:
            choice, u = (d.get("choices") or [{}])[0], d.get("usage") or {}
            message, reason, n_in, n_out = choice.get("message"), choice.get("finish_reason"), u.get("prompt_tokens"), u.get(
                "completion_tokens")
        text = re.sub(r"<think>.*?</think>", "", (message or {}).get("content") or "", flags=re.S).strip()
        return text, {"input": n_in or 0, "output": n_out or 0, "done_reason": reason, "wall_s": round(time.time() - t0, 2),
                      **({"load_s": round(d["load_duration"] / 1e9, 2)} if d.get("load_duration") else {})}, (message or {})

    @staticmethod
    def _size(m: dict) -> int:
        return len(m.get("content") or "") + (len(json.dumps(m["tool_calls"])) if m.get("tool_calls") else 0)

    def _fit(self, messages: list, extra_chars: int = 0, chars_per_token: float = CHARS_PER_TOKEN) -> list:
        """Keep the prompt and the newest messages; the oldest tool results are replaced by a stub until it fits.
        ``extra_chars``: what else the request carries (the tools list); ``chars_per_token``: measured on the last reply."""
        budget = (self.context_tokens - MAX_OUTPUT_TOKENS) * chars_per_token - extra_chars
        msgs = [dict(m) for m in messages]
        for m in msgs[1:-1]:
            if sum(self._size(x) for x in msgs) <= budget:
                break
            if m["role"] in ("user", "tool") and len(m.get("content") or "") > 200:
                m["content"] = m["content"][:120] + " ... [dropped to save context]"
        return msgs

    # ------------------------------------------------------------ tools
    def _tool(self, rd: RunDir, name: str, args: dict) -> tuple[str, dict, str, bool]:
        """(name in the log, input in the log, result text, is_error)."""
        mode = rd.task["mode"]
        if name not in self.allowed_names():  # D-88.1: a tool the arm does not offer is never run (no network call)
            log_name = {"fetch_url": "WebFetch", "web_search": "WebSearch"}.get(name, str(name))
            return log_name, args, (f"error: tool {name!r} is not available in the {self.arm} arm of this run "
                                    f"(tools: {', '.join(sorted(self.allowed_names()))})"), True
        try:
            if name == "fetch_url":
                url = str(args["url"])
                return "WebFetch", {"url": url}, fetch_url(url, mode, allow_private=self.allow_private), False
            if name in ("web_search", "news_search"):
                if self.search is stub_search:
                    raise ValueError("search provider is unavailable")
                q = str(args["query"])
                hits = self.search(q, as_of=rd.task["as_of"]) if getattr(self.search, "wants_as_of", False) else self.search(q)
                return "WebSearch", args, answer_news(hits, mode), False  # here the results CAN be filtered
            if name == "kalshi_tool":
                policy = Policy(json.loads(rd.run_file.read_text(encoding="utf-8")))
                code, out = run_tool([str(x) for x in args["argv"]], policy, self.kalshi_fetch)
                return name, args, json.dumps(out, ensure_ascii=False), code != 0
            if name == "base_rate":
                log_in, out, bad = base_rate_tool(args, rd.task, self.base_rate_table)
                return name, log_in, out, bad
            if name == "update_sizes":
                return name, args, *update_sizes_tool(args, rd.task)
            if name == "python_calc":
                return name, args, json.dumps(calc(str(args["code"]))), False
            if name == "update_math":
                out = forecast_arithmetic(float(args["prior"]), [float(x) for x in args["log_lrs"]])
                return name, args, json.dumps(out), False
            return str(name), args, f"unknown tool {name!r}", True
        except (KeyError, TypeError, ValueError, ArithmeticError, PermissionError, RuntimeError, OSError) as e:
            log_name = {"fetch_url": "WebFetch", "web_search": "WebSearch", "news_search": "WebSearch"}.get(name, name)
            return log_name, args, f"error: {type(e).__name__}: {str(e)[:300]}", True

    def preflight(self) -> Optional[str]:
        return ollama_problem(self.base_url, self.model) if self.api == "ollama" else None

    def invoke(self, rd: RunDir, prompt: str) -> dict:
        res = self._invoke_native(rd, prompt) if self.tool_api == "native" else self._invoke_json(rd, prompt)
        if res["status"] == "error" and self.api == "ollama" and not server_returns(self.base_url):
            return {**res, "status": "server_down", "error": f"{self.base_url} does not answer any more ({res['error']})"}
        return res

    def _invoke_json(self, rd: RunDir, prompt: str) -> dict:
        t0, tokens, turns = time.time(), {"input": 0, "output": 0}, 0
        messages = [{"role": "user", "content": prompt}]
        calls: dict = {}
        reasons: dict = {}
        warned = nudged = used_tool = False
        had_record = rd.output.exists()  # a repair: the record only needs its fix

        def event(**e) -> None:
            append_record(rd.transcript, {"_at": utc_iso(), **e})

        def end(status: str, error: Optional[str] = None) -> dict:
            out = {"status": status, "error": error, "num_turns": turns, "assistant_turns": turns, "model": self.model,
                   "wall_s": round(time.time() - t0, 2), "tokens": tokens, "done_reasons": reasons, "loop_warnings": int(warned),
                   "nudged": int(nudged)}
            event(type="result", subtype=status, is_error=status != "ok", **{k: out[k] for k in (
                "num_turns", "error", "wall_s", "tokens", "done_reasons", "loop_warnings", "nudged")})
            return out

        event(type="system", subtype="init", model=self.model, endpoint=self.endpoint, format=self.format,
              tools=self.tool_names(rd.task["mode"]))
        while turns < self.step_cap:
            left = self.timeout_s - (time.time() - t0)
            if left <= 0:
                return end("timeout", f"no record after {self.timeout_s:.0f} s")
            try:
                text, usage, _ = self._chat(self._fit(messages), left)
            except (OSError, ValueError, urllib.error.URLError) as e:
                return end("timeout" if isinstance(e, TimeoutError) else "error", f"{type(e).__name__}: {str(e)[:300]}")
            turns += 1
            tokens["input"] += usage["input"]
            tokens["output"] += usage["output"]
            reasons[str(usage["done_reason"])] = reasons.get(str(usage["done_reason"]), 0) + 1
            event(type="runner", event="reply", turn=turns, **usage)
            d = extract_json(text) or {}
            rec = d.get("record") if isinstance(d.get("record"), dict) else d if "base_rate" in d else None
            content = [{"type": "text", "text": text}]
            if rec is not None and not (used_tool or nudged or had_record) and turns < self.step_cap - 1:
                nudged = True
                event(type="assistant", message={"model": self.model, "content": content})
                messages += [{"role": "assistant", "content": text[:6000]}, {"role": "user", "content": NO_TOOL_YET}]
                continue
            if rec is not None:
                event(type="assistant", message={"model": self.model, "content": content})
                rd.output.write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
                return end("ok")
            name, args = d.get("tool"), d.get("args") if isinstance(d.get("args"), dict) else {}
            key = json.dumps([name, args], sort_keys=True)
            calls[key] = calls.get(key, 0) + 1
            if loops(text) or (name and calls[key] >= SAME_CALL):
                event(type="assistant", message={"model": self.model, "content": content})
                if warned:
                    return end("loop", "the model repeats itself")
                warned = True
                reply = "You are repeating yourself. Reply with a different tool call or with the finished record."
            elif not name:
                event(type="assistant", message={"model": self.model, "content": content})
                reply = "That was not one JSON object with \"tool\" or \"record\". Reply with exactly one."
                if usage["done_reason"] == "length":
                    reply = f"Your reply was cut off at {MAX_OUTPUT_TOKENS} tokens. " + reply + " Keep every text field short."
            else:
                log_name, log_input, result, bad = self._tool(rd, str(name), args)
                tid, used_tool = f"t{turns}", True
                event(type="assistant", message={"model": self.model, "content": content + [
                    {"type": "tool_use", "id": tid, "name": log_name, "input": log_input}]})
                event(type="user", message={"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": tid, "content": result, "is_error": bad}]})
                cut = result[:RESULT_CHARS] + (" ... [cut]" if len(result) > RESULT_CHARS else "")
                reply = f"Result of {name}:\n{cut}"
            if turns == self.step_cap - 1:
                reply += "\n\nThis is your LAST reply: send the finished {\"record\": {...}} now."
            messages += [{"role": "assistant", "content": text[:6000]}, {"role": "user", "content": reply}]
        return end("step_cap", f"no record in {self.step_cap} replies")

    def _invoke_native(self, rd: RunDir, prompt: str) -> dict:
        """The same loop with ollama's native tool calls: the model answers with ``message.tool_calls`` (run here, answered
        with ``tool`` messages) or with the record as JSON in its text. Same events, counters, caps and loop detector."""
        t0, tokens, turns = time.time(), {"input": 0, "output": 0}, 0
        specs = self._specs(rd.task["mode"])
        allowed = {t["function"]["name"] for t in specs}
        spec_chars, cpt = len(json.dumps(specs)), CHARS_PER_TOKEN  # cpt: chars per token, re-measured after every reply
        messages: list = [{"role": "user", "content": prompt}]
        calls: dict = {}
        reasons: dict = {}
        warned = nudged = used_tool = False
        had_record = rd.output.exists()
        last = "\n\nThis is your LAST reply: send the finished {\"record\": {...}} now, as text, with no tool call."

        def event(**e) -> None:
            append_record(rd.transcript, {"_at": utc_iso(), **e})

        def end(status: str, error: Optional[str] = None) -> dict:
            out = {"status": status, "error": error, "num_turns": turns, "assistant_turns": turns, "model": self.model,
                   "wall_s": round(time.time() - t0, 2), "tokens": tokens, "done_reasons": reasons, "loop_warnings": int(warned),
                   "nudged": int(nudged)}
            event(type="result", subtype=status, is_error=status != "ok", **{k: out[k] for k in (
                "num_turns", "error", "wall_s", "tokens", "done_reasons", "loop_warnings", "nudged")})
            return out

        event(type="system", subtype="init", model=self.model, endpoint=self.endpoint, format=self.format, tool_api="native",
              tools=sorted(allowed))
        while turns < self.step_cap:
            left = self.timeout_s - (time.time() - t0)
            if left <= 0:
                return end("timeout", f"no record after {self.timeout_s:.0f} s")
            try:
                sent = self._fit(messages, spec_chars, cpt)
                text, usage, msg = self._chat(sent, left, specs)
            except (OSError, ValueError, urllib.error.URLError) as e:
                return end("timeout" if isinstance(e, TimeoutError) else "error", f"{type(e).__name__}: {str(e)[:300]}")
            turns += 1
            tokens["input"] += usage["input"]
            tokens["output"] += usage["output"]
            reasons[str(usage["done_reason"])] = reasons.get(str(usage["done_reason"]), 0) + 1
            if usage["input"] > 500:  # web pages and JSON take more tokens per character than prose: measure, never trust 3.2
                cpt = max(1.5, min(CHARS_PER_TOKEN, 0.95 * (sum(self._size(m) for m in sent) + spec_chars) / usage["input"]))
            event(type="runner", event="reply", turn=turns, chars_per_token=round(cpt, 3), **usage)
            tcalls = parse_tool_calls(msg)
            content = [{"type": "text", "text": text}] if text else []
            rec = None
            for name, args in tcalls:  # a record sent as a tool call is accepted too
                if name in ("submit_record", "record", "final_record"):
                    rec = args.get("record") if isinstance(args.get("record"), dict) else args
            if rec is None and not tcalls:
                d = extract_json(text) or {}
                rec = d.get("record") if isinstance(d.get("record"), dict) else d if "base_rate" in d else None
            if rec is not None and not (used_tool or nudged or had_record) and turns < self.step_cap - 1:
                nudged = True
                event(type="assistant", message={"model": self.model, "content": content or [{"type": "text", "text": "(record)"}]})
                messages += [{"role": "assistant", "content": text[:6000]}, {"role": "user", "content": NO_TOOL_YET_NATIVE}]
                continue
            if rec is not None:
                event(type="assistant", message={"model": self.model, "content": content or [{"type": "text", "text": json.dumps(
                    {"record": rec}, ensure_ascii=False)}]})
                rd.output.write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
                return end("ok")
            if not tcalls:
                event(type="assistant", message={"model": self.model, "content": content})
                if loops(text):
                    if warned:
                        return end("loop", "the model repeats itself")
                    warned = True
                    reply = "You are repeating yourself. Call a different tool or send the finished record."
                else:
                    reply = "That was neither a tool call nor the finished record. Call a tool, or reply with only {\"record\": {...}}."
                    if usage["done_reason"] == "length":
                        reply = f"Your reply was cut off at {MAX_OUTPUT_TOKENS} tokens. " + reply + " Keep every text field short."
                if turns == self.step_cap - 1:
                    reply += last
                messages += [{"role": "assistant", "content": text[:6000]}, {"role": "user", "content": reply}]
                continue
            repeated = loops(text)
            for name, args in tcalls:
                key = json.dumps([name, args], sort_keys=True)
                calls[key] = calls.get(key, 0) + 1
                repeated = repeated or calls[key] >= SAME_CALL
            if repeated and warned:
                event(type="assistant", message={"model": self.model, "content": content})
                return end("loop", "the model repeats itself")
            warned = warned or repeated
            uses, results, tool_msgs = [], [], []
            for i, (name, args) in enumerate(tcalls):
                tid = f"t{turns}" if len(tcalls) == 1 else f"t{turns}.{i + 1}"
                if repeated:
                    out = "not run: you are repeating yourself. Call a different tool or send the finished record."
                elif i >= TOOLS_PER_REPLY:
                    out = f"not run: at most {TOOLS_PER_REPLY} tool calls per reply"
                elif name not in allowed:
                    log_name, log_input, result, bad = name or "?", args, f"unknown tool {name!r}", True
                    out = None
                else:
                    log_name, log_input, result, bad = self._tool(rd, name, args)
                    used_tool, out = True, None
                if out is not None:
                    tool_msgs.append({"role": "tool", "tool_name": name, "content": out})
                    continue
                uses.append({"type": "tool_use", "id": tid, "name": log_name, "input": log_input})
                results.append({"type": "tool_result", "tool_use_id": tid, "content": result, "is_error": bad})
                cut = result[:RESULT_CHARS] + (" ... [cut]" if len(result) > RESULT_CHARS else "")
                tool_msgs.append({"role": "tool", "tool_name": name, "content": cut})
            event(type="assistant", message={"model": self.model, "content": content + uses})
            if results:
                event(type="user", message={"role": "user", "content": results})
            messages.append({"role": "assistant", "content": text[:6000], "tool_calls": msg.get("tool_calls")})
            messages += tool_msgs
            if turns == self.step_cap - 1:
                messages.append({"role": "user", "content": last.strip()})
        return end("step_cap", f"no record in {self.step_cap} replies")

    def logs(self, rd: RunDir) -> tuple[list, list, str]:
        t = parse_file(rd.transcript)
        return t.tool_log(), t.retrieval_log(rd.task["mode"]), (t.texts[-1] if t.texts else "")


def _get(url: str, timeout: float) -> bytes:
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url, timeout=timeout) as r:
        return r.read()


def server_answers(base_url: str, timeout: float = 10) -> bool:
    """Any HTTP answer counts; only a refused, reset or silent connection is a server that is down."""
    try:
        _get(base_url.rstrip("/") + "/api/version", timeout)
    except urllib.error.HTTPError:
        return True
    except (OSError, http.client.HTTPException):
        return False
    return True


RETURN_WAIT_S, RETURN_POLL_S = 60.0, 5.0


def server_returns(base_url: str) -> bool:
    """Wait up to a minute for a server that is only restarting; the batch then repeats the run like any other error."""
    end = time.monotonic() + RETURN_WAIT_S
    while not server_answers(base_url):
        if time.monotonic() >= end:
            return False
        time.sleep(RETURN_POLL_S)
    return True


def ollama_problem(base_url: str, model: str, timeout: float = 10) -> Optional[str]:
    """None when ollama answers and has the model, else what is wrong. Loads no model."""
    try:
        names = {m.get("name") for m in json.loads(_get(base_url.rstrip("/") + "/api/tags", timeout)).get("models") or []}
    except (OSError, ValueError, AttributeError, http.client.HTTPException) as e:
        return f"ollama does not answer at {base_url} ({type(e).__name__}: {str(e)[:200]})"
    if not {model, f"{model}:latest"} & names:
        return f"ollama at {base_url} has no model {model!r} (it has {', '.join(sorted(map(str, names))) or 'none'})"
    return None


def check_main(argv: Optional[Sequence[str]] = None) -> int:
    """``ollama-check``: exit 0 when ``run-local`` could start, 1 when not (the pilot asks before it spends an Opus run)."""
    ap = argparse.ArgumentParser(prog="python -m implied.method ollama-check")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    try:
        a = ap.parse_args(list(argv) if argv is not None else None)
    except SystemExit as e:
        return int(e.code or 0)
    problem = ollama_problem(a.base_url, a.model)
    print(json.dumps({"ok": problem is None, "problem": problem}))
    return 0 if problem is None else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m implied.method run-local", description="Local runner: an OpenAI-compatible "
                                 "endpoint with a JSON tool loop; same files and checks as `run`.")
    add_common(ap)
    ap.add_argument("--model", required=True, help="model name the server knows")
    ap.add_argument("--base-url", required=True, help="e.g. http://127.0.0.1:8080/v1, or http://127.0.0.1:11434 with --api ollama "
                    "(no default: never hit a server by accident)")
    ap.add_argument("--api", choices=APIS, default="openai", help="ollama = its native /api/chat, with the context length and "
                    "the sampling in each request (default %(default)s)")
    ap.add_argument("--format", choices=FORMATS, help="json = the server forces valid JSON (default: json for ollama, else none)")
    ap.add_argument("--search", help="module:function, query -> [{url, title, snippet}] (default: no search)")
    ap.add_argument("--tool-api", choices=TOOL_APIS, help="native = ollama's tools field and tool_calls (default: native for "
                    "ollama, else json = one JSON object per reply)")
    ap.add_argument("--news-src", nargs="?", const=str(NEWS_SRC), help="give the model news_search: the frozen GKG news corpus "
                    "(package implied.news), run as a subprocess from this source folder (default %(const)s); past as-ofs only")
    ap.add_argument("--news-index", help="index.sqlite of the news corpus (default: the package's)")
    ap.add_argument('--news-snapshot', help='registered news snapshot ID for a paired pilot run')
    ap.add_argument("--arm", choices=("comparison", "live"), default="comparison", help="comparison (default, D-88.1): "
                    "base_rate, update_sizes, kalshi_tool, news_search, python_calc, update_math, the same as B; live adds fetch_url")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--step-cap", type=int, default=STEP_CAP)
    ap.add_argument("--timeout", type=float, default=1200)
    try:
        a = ap.parse_args(list(argv) if argv is not None else None)
    except SystemExit as e:
        return int(e.code or 0)
    search, search_name = stub_search, a.search or "stub"
    if a.news_snapshot and (a.search or a.news_src or a.news_index):
        print('error: --news-snapshot and custom search options are mutually exclusive', file=sys.stderr)
        return 2
    if a.news_src and a.search:
        print("error: give --search or --news-src, not both", file=sys.stderr)
        return 2
    tool_api = a.tool_api or ("native" if a.api == "ollama" else "json")
    if a.arm == "comparison" and (a.search or tool_api != "native"):  # D-88.1: only the frozen news search, native tools
        print("error: --arm comparison takes only the frozen news search (--news-src) and the native tool API "
              "(--api ollama); --search and --tool-api json are for --arm live", file=sys.stderr)
        return 2
    snap = None
    snapshot_ref = None
    if a.news_snapshot:
        from .arms import registered_news
        try:
            a.news_src, a.news_index, snapshot_ref = registered_news(a.news_snapshot)
        except (OSError, ValueError, RuntimeError) as exc:
            print(f'error: {exc}', file=sys.stderr)
            return 2
    elif not a.news_src and (a.news_index or a.arm == 'comparison'):
        a.news_src = str(NEWS_SRC)
    if a.news_src:
        from .arms import news_snapshot
        search = NewsSearch(a.news_src, index=a.news_index)
        snap = news_snapshot(str(a.news_src), None, a.news_index)
        search_name = "news-corpus" + (f":{a.news_index}" if a.news_index else "")
    elif a.search:
        module, _, func = a.search.partition(":")
        try:
            search = getattr(importlib.import_module(module), func)
        except (ImportError, AttributeError, ValueError) as e:
            print(f"error: --search {a.search}: {e}", file=sys.stderr)
            return 2
    return run_cli(a, LocalBackend(a.model, a.base_url, search=search, step_cap=a.step_cap, timeout_s=a.timeout, seed=a.seed,
                                   search_name=search_name, api=a.api,
                                   fmt=a.format or ("json" if a.api == "ollama" else "none"),
                                   tool_api=a.tool_api or ("native" if a.api == "ollama" else "json"), arm=a.arm,
                                   news_snapshot=snap, snapshot_ref=snapshot_ref))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
