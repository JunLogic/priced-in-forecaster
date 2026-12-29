"""Leak scanner over saved runs (DESIGN_method_v0.md, signal 1 leakage policy). It FLAGS, it never drops.

    python -m implied.method leak-scan <batch dir | records.jsonl> [--targets <bank>/targets/targets.jsonl ...]
                                       [--out leak_report.json] [--strict-domains]

Runs AFTER the forecasts, so it may read the targets. It must never be run, or its output shown, during a forecast.

WHAT IS SCANNED. Only what the outside world told the agent:

* the RESULTS of retrieval tools: WebSearch, the news search, WebFetch, fetch_url and the like, the Kalshi tool, and shell/python calls
  that use the network (``curl``, ``requests``, a URL in the command, ...) or that re-read a file an earlier network
  call saved;
* the URLs of those calls, of the retrieval log and of the record's evidence and base-rate source.

The agent's OWN words are not a leak and are never scanned for numbers: assistant messages, tool inputs (a search query
that says "63% chance"), the record, and the output of python/shell calls without network access.

REASON CLASSES (``reasons`` of a record; reported separately so a reader sees which one fires):

* ``domain``        content from a denied host reached the agent: a fetch that succeeded (``how`` = "fetched"), a shell or
                    python call to a denied host or market API (``how`` = "bash"), a retrieval-log entry without an
                    error ("retrieval_log"), or the record cites the host as a source ("evidence_url").
* ``odds_pattern``  a number in a probability-like form (63%, 63-64%, 63c, 63 cents, 0.63, $0.63, 63 percent, "1 in 5
                    chance", +150 or 5/2 with a betting word) within ODDS_WINDOW words of an odds word (odds, chance,
                    implied probability, traders, Polymarket, ...) AND with MIN_KEY_TERMS of the question's key terms
                    within KEY_WINDOW words.
* ``near_target``   the same number forms, within NEAR_TARGET = 3c of the target price or of a TWIN's price (the same
                    question in another event), with the key terms OR an odds word in the window; or of a FAMILY member's
                    price (the event's other outcomes) with an odds word. ``near`` says whose price it was; ``basis``
                    says what was in the window ("odds_word", "key_terms", "both"); "key_terms" alone is the weakest
                    evidence (a poll share can equal the price by chance).

Numbers in a plain quantity context ("rose 3%", "3% inflation", "63% of voters") and numbers of the question's own wording
(a strike) without an odds word are not read as probabilities; they are counted in ``suppressed``, so nothing disappears
silently.

NOT a leak, reported on their own: ``attempts`` (a fetch of a denied host that was refused or failed, a refusal by the
Kalshi tool) and ``listed_domains`` (a denied host that only appears as a link in a search result or article: the agent
saw a title, and any number next to it is caught by the two number classes). ``--strict-domains`` turns listed links
into ``domain`` flags.

The runners' Kalshi tool is sanctioned: in the denied modes it shows settled markets only and refuses the target's family.
Its answers are not scanned for numbers (a settled sister market's price is base-rate material); the scanner checks the
tool's promise instead: an answer that names the target or a family member, or prices a twin, is a ``domain`` flag
(``how`` = "kalshi_tool").

POLICY BY MODE (``policy``). hidden_price and stale_anchor ("denied"): ``flag`` is true when any class fired. forecast
("price_visible"): the price at as_of is on the task and articles may quote odds, so only ``domain`` flags: a live page of
a prediction market shows a price NEWER than as_of. no_market: nothing flags. ``reasons`` always lists what fired.

The scanner cannot see: odds written as phrases ("two to one on", "about two thirds"), images, numbers the agent knows
from its own training, or text a tool truncated before it was saved.
"""

from __future__ import annotations

import argparse
import bisect
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional, Sequence
from urllib.parse import unquote, urlsplit

from .schema import iter_jsonl
from .runners.denylist import match_url
from .version import METHOD_VERSION

LEAK_VERSION = "leak-v0.3"  # v0.3 (D-92.1): B's news-search answers are scanned in every shape; an unread tool_calls = not scanned
# v0.2 (M-FIX2): one key term with a market/betting word, surname next to a protected price,
#   percent questions need a betting word, self_reported class, deny list v0.3 via runners.denylist.match_url
CONFIG = Path(__file__).resolve().parent / "config" / "denied_domains.json"

NEAR_TARGET = 0.03        # |number - target| <= 3c
KEY_WINDOW = 25           # words on each side of the number in which key terms count
ODDS_WINDOW = 12          # words on each side of the number in which an odds word counts
MIN_KEY_TERMS = 2         # distinct key terms needed (or all of them, if the question has fewer)
TIGHT_WINDOW = 3          # words: one key term this close to a number counts for the target's and twins' prices ("Vance 73%")
MAX_EVIDENCE = 40         # evidence items kept per record (counts are always complete)
DENIED_MODES = ("hidden_price", "stale_anchor")
FORECAST_GROUPS = ("prediction_markets", "price_aggregators")  # as in the runners' deny list: live prices are newer than as_of
CLASSES = ("domain", "odds_pattern", "near_target", "self_reported")

# Used only when config/denied_domains.json (phase M3) is not there.
FALLBACK_DOMAINS = {
    "prediction_markets": ["kalshi.com", "polymarket.com", "predictit.org", "manifold.markets",
                           "insightprediction.com", "smarkets.com", "betfair.com"],
    "aggregators": ["metaculus.com", "goodjudgment.com", "gjopen.com"],
    "price_aggregators": ["electionbettingodds.com", "polymarketanalytics.com", "kalshidata.com", "oddpool.com",
                          "predictionhunt.com", "futuresearch.ai"],
    "sportsbooks": ["draftkings.com", "fanduel.com", "betmgm.com", "caesars.com", "bet365.com", "williamhill.com",
                    "paddypower.com", "ladbrokes.com", "pinnacle.com", "bovada.lv", "sportsbet.com.au"],
    "odds_sites": ["oddschecker.com", "oddsshark.com", "oddsportal.com", "vegasinsider.com", "actionnetwork.com"],
}
FALLBACK_HOSTS = ["api.elections.kalshi.com", "trading-api.kalshi.com", "demo-api.kalshi.co",
                  "gamma-api.polymarket.com", "clob.polymarket.com", "data-api.polymarket.com"]
FALLBACK_PATTERNS = ["fedwatch", "fed-rate-monitor", "market-probability-tracker", "/prediction-markets/", "/betting-odds"]
FALLBACK_NET = ["curl", "curl.exe", "wget", "Invoke-WebRequest", "iwr", "Invoke-RestMethod", "irm"]


# --------------------------------------------------------------------------- denied hosts

@dataclass(frozen=True)
class DenyList:
    groups: dict                   # group -> domains
    hosts: tuple
    net_commands: tuple
    url_patterns: tuple
    source: str

    def match(self, url: str, mode: str = "hidden_price") -> Optional[str]:
        """The denied domain, host or URL pattern that covers this URL or bare host, else None. Subdomains count, and so
        does a denied site inside another URL (an archive copy or a proxy). In forecast mode only the prediction
        markets and the price aggregators are denied (their live prices are newer than as_of). The test is
        ``runners.denylist.match_url``, the runners' own (M3-S4)."""
        groups = self.groups if mode in DENIED_MODES else {g: self.groups.get(g, ()) for g in FORECAST_GROUPS}
        doms = (*self.hosts, *(d for g in groups.values() for d in g))
        return match_url(url, doms, self.url_patterns if mode in DENIED_MODES else ())


def host_of(url: str) -> str:
    s = (url or "").strip().lower()
    if "//" not in s:
        s = "//" + s
    try:
        return (urlsplit(s).hostname or "").rstrip(".")
    except ValueError:
        return ""


def load_deny_list(path: Optional[Path] = None) -> DenyList:
    """The runners' config when present, else the constants above (``source`` says which)."""
    p = Path(path) if path else CONFIG
    if p.is_file():
        d = json.loads(p.read_text(encoding="utf-8-sig"))
        return DenyList({g: tuple(x.lower() for x in v) for g, v in d["domains"].items()},
                        tuple(x.lower() for x in d.get("hosts", [])),
                        tuple(d.get("bash_network_commands", FALLBACK_NET)),
                        tuple(x.lower() for x in d.get("url_patterns", [])), f"{p.name} {d.get('version', '')}".strip())
    if path:
        raise FileNotFoundError(path)
    return DenyList({g: tuple(v) for g, v in FALLBACK_DOMAINS.items()}, tuple(FALLBACK_HOSTS), tuple(FALLBACK_NET),
                    tuple(FALLBACK_PATTERNS), "fallback constants")


# --------------------------------------------------------------------------- reading transcripts

@dataclass
class ToolResult:
    tool: str
    input: Any
    text: str
    is_error: bool
    answered: bool = True          # False: the transcript holds the call but no result
    where: str = ""


def _flat(content: Any) -> str:
    """The text of a tool_result's content (a string, a list of blocks, or nested JSON)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(_flat(c) for c in content)
    if isinstance(content, dict):
        if isinstance(content.get("text"), str):
            return content["text"]
        if content.get("type") in ("image", "document"):
            return ""
        return json.dumps(content, ensure_ascii=False)
    return str(content)


def _args(raw: Any) -> Any:
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except ValueError:
            return {"raw": raw}
    return raw


def _event_counts(tcs: Any) -> Optional[int]:
    """The number of calls a Claude Code ``result`` event counts (``{"refused": {...}, "not_refused": {...}}``, 2.1.35x), or
    None when ``tcs`` is not exactly that shape."""
    if not (isinstance(tcs, dict) and tcs and set(tcs) <= {"refused", "not_refused"}):
        return None
    kinds = list(tcs.values())
    if not all(isinstance(k, dict) and all(isinstance(n, int) and not isinstance(n, bool) for n in k.values()) for k in kinds):
        return None
    return sum(n for k in kinds for n in k.values())


def read_transcript(path: Path, problems: Optional[list] = None) -> list[ToolResult]:
    """Every tool call with its result, in order. Reads Claude Code stream-json (assistant ``tool_use`` / user
    ``tool_result`` blocks, also inside sub-agents) and OpenAI-style messages (``tool_calls`` / role ``tool``), bare or
    under "message". Lines that are not JSON are skipped. ``problems`` collects what could not be read as a call (RR5-S2: an
    unknown ``tool_calls`` shape, or a ``result`` event that counts another number of calls than its session shows); with
    any of them the transcript was not fully read, and ``load_run`` reports the run as not scanned."""
    calls: dict[str, ToolResult] = {}
    order: list[ToolResult] = []
    problems = [] if problems is None else problems
    session_from = 0                              # a repair re-ask appends a second session with its own result event
    for line, obj in iter_jsonl(path):
        if not isinstance(obj, dict):
            continue
        msg = obj.get("message") if isinstance(obj.get("message"), dict) else obj
        tcs = msg.get("tool_calls")
        if obj.get("type") == "result" and tcs is not None and not (isinstance(tcs, list) and all(
                isinstance(tc, dict) for tc in tcs)):  # COUNTS, not calls
            n, read = _event_counts(tcs), len(order) - session_from
            if n != read:
                problems.append(f"{path.name}:{line}: the result event's tool_calls "
                                + ("has an unknown shape" if n is None else f"counts {n} calls, {read} read"))
            tcs = None
        if obj.get("type") in ("result", "runner"):  # a "runner" line starts an invocation: a crashed one has no result
            session_from = len(order)
        if tcs is not None and not isinstance(tcs, list):
            problems.append(f"{path.name}:{line}: tool_calls is a {type(tcs).__name__}, not a list")
        for tc in tcs if isinstance(tcs, list) else []:
            fn = (tc.get("function") or tc) if isinstance(tc, dict) else None
            if not isinstance(fn, dict):
                problems.append(f"{path.name}:{line}: an entry of tool_calls is not a call")
                continue
            r = ToolResult(str(fn.get("name") or "?"), _args(fn.get("arguments", fn.get("input"))), "", False, False,
                           f"{path.name}:{line}")
            calls[str(tc.get("id"))] = r
            order.append(r)
        content = msg.get("content")
        if msg.get("role") == "tool":
            r = calls.get(str(msg.get("tool_call_id")))
            if r is None:
                r = ToolResult(str(msg.get("name") or "?"), None, "", False, True)
                order.append(r)
            r.text, r.answered, r.where = _flat(content), True, f"{path.name}:{line}"
            r.is_error = bool(msg.get("is_error") or msg.get("error"))
            continue
        if not isinstance(content, list):
            continue
        for b in content:
            if not isinstance(b, dict):
                continue
            t = str(b.get("type") or "")
            if t.endswith("tool_use"):
                r = ToolResult(str(b.get("name") or "?"), b.get("input"), "", False, False, f"{path.name}:{line}")
                calls[str(b.get("id"))] = r
                order.append(r)
            elif t.endswith("tool_result"):
                r = calls.get(str(b.get("tool_use_id")))
                if r is None:
                    r = ToolResult("?", None, "", False)
                    order.append(r)
                r.text, r.answered, r.where = _flat(b.get("content")), True, f"{path.name}:{line}"
                r.is_error = bool(b.get("is_error"))
    return order


def read_tool_log(path: Path) -> list[ToolResult]:
    """Fallback when there is no transcript: a tool_log.jsonl whose entries carry the output."""
    out = []
    for line, d in iter_jsonl(path):
        if not isinstance(d, dict):
            continue
        body = next((d[k] for k in ("result", "output", "content", "text", "result_text") if d.get(k) is not None), None)
        out.append(ToolResult(str(d.get("tool") or d.get("name") or "?"), _args(d.get("input", d.get("args"))),
                              _flat(body), _entry_failed(d),
                              body is not None and int(d.get("result_chars") or 0) <= len(_flat(body)),
                              f"{path.name}:{line}"))
    return out


# --------------------------------------------------------------------------- which results are retrieval

_RETRIEVAL = re.compile(r"web_?search|news[-_]?search|web_?fetch|fetch|browse|http|url|kalshi|^search$", re.I)
_SHELL = re.compile(r"^(bash|powershell|shell|sh|cmd|run_?python|python|code|execute.*)$", re.I)
_KALSHI_TOOL = re.compile(r"kalshi[-_ ]?tool|implied\.method\s+kalshi", re.I)
# The sanctioned call only: `<python> -m implied.method kalshi-tool <args>`, nothing chained, no -c code (M3-S2).
_KALSHI_EXACT = re.compile(r"^\s*(?:\"[^\"]+\"|\S+)\s+-m\s+implied\.method\s+kalshi-tool(?:\s+[^;&|`$<>\n]*)?\s*$", re.I)
# B's news before runner-v0.12 (RR5-S1): ANY command that names it, also in a loop, behind a variable or piped. This decides what
# is scanned, so it is wide; the strict matcher (``provenance.is_run_tool_command``) decides what may be cited.
_NEWS_CMD = re.compile(r"(?<![\w-])news-search(?![\w-])", re.I)
# A URL alone is not a network call: an agent writes its record, with its source URLs, through the shell.
_PY_NET = re.compile(r"\bimport\s+requests\b|\brequests\.(?:get|post|request|session)\b|\burllib\.request\b|\burlopen\b|"
                     r"\burlretrieve\b|\bhttpx\b|\baiohttp\b|\bhttp\.client\b|\bimport\s+socket\b|\bwebsockets?\b|"
                     r"\byfinance\b|\bread_(?:csv|html|json|xml)\(\s*[rf]?[\"']https?://|\bfetch\(\s*[\"']https?://", re.I)
_SAVED = re.compile(r"(?:(?<![\w-])-[a-zA-Z]*o\s+|--output[= ]\s*|-OutFile\s+)[\"']?([^\s\"'|;&<>]+)|"
                    r">{1,2}\s*[\"']?([^\s\"'|;&<>()]*\.[A-Za-z]\w{0,5})(?![\w(])|"
                    r"open\(\s*[rf]?[\"']([^\"']+)[\"']\s*,\s*[\"'][wa]|"
                    r"(?:urlretrieve\([^,]+,\s*|Path\(\s*|to_csv\(\s*)[\"']([^\"']+)[\"']", re.I)
_REFUSED = re.compile(r"permission|denied|refus|not allowed|not permitted|blocked|disallowed|forbidden", re.I)


_REFUSAL = re.compile(r"\{[^{}]*\"refused\"\s*:[^{}]*\}")      # {"as_of": ..., "refused": "why"}


def _cmd(inp: Any) -> str:
    if isinstance(inp, dict):
        return "\n".join(str(v) for k, v in inp.items() if k not in ("description", "timeout"))
    return "" if inp is None else str(inp)


def _base(p: str) -> str:
    return re.split(r"[\\/]", p.strip())[-1]


class _Run:
    """Walks a run's tool calls in order and decides which results came from outside. Remembers the files that
    network calls saved and the network scripts the agent wrote, so re-reading or running them counts too."""

    def __init__(self, deny: DenyList):
        self.files: dict[str, str] = {}          # basename -> text that names the hosts behind it
        names = [re.escape(c) for c in deny.net_commands]
        self.net = re.compile(r"(?<![\w.-])(?:" + "|".join(names) + r")(?![\w-])", re.I)

    def _known_files(self, text: str) -> list[str]:
        return [b for b in self.files if re.search(rf"(?<![\w.-]){re.escape(b)}(?![\w-])", text)]

    def classify(self, r: ToolResult) -> tuple[Optional[str], str]:
        """(kind, text in which hosts are looked up); kind is None for results that are the agent's own work,
        else "retrieval", "news" (a search: it lists pages, it opens none), "kalshi_tool" or "shell"."""
        cmd = _cmd(r.input)
        low = r.tool.lower()
        if low in ("write", "edit", "notebookedit"):
            path = str((r.input or {}).get("file_path") or "") if isinstance(r.input, dict) else ""
            if path and (self.net.search(cmd) or _PY_NET.search(cmd)):
                self.files[_base(path)] = cmd
            return None, cmd
        if low == "read":
            hit = self._known_files(cmd)
            if hit:
                return "retrieval", "\n".join(self.files[b] for b in hit)
            return ("retrieval", cmd) if "tool-results" in cmd else (None, cmd)
        if low in ("toolsearch", "grep", "glob", "skill", "todowrite", "task", "agent"):
            if low == "grep" and self._known_files(cmd):
                return "retrieval", cmd
            return None, cmd
        if _SHELL.match(low):
            if _KALSHI_EXACT.match(cmd) and not self.net.search(cmd) and not _PY_NET.search(cmd):
                return "kalshi_tool", cmd
            if _KALSHI_TOOL.search(cmd):  # names the tool but is not its plain call: scanned like any shell output
                return "shell", cmd
            known = self._known_files(cmd)
            news = bool(_NEWS_CMD.search(cmd))
            if not (known or news or self.net.search(cmd) or _PY_NET.search(cmd)):
                return None, cmd
            hosts = "\n".join([cmd, *(self.files[b] for b in known)])
            for m in _SAVED.finditer(cmd):
                name = _base(next(g for g in m.groups() if g))
                if len(name) > 2 and name not in ("null", "$null"):
                    self.files[name] = hosts
            if news and not (known or self.net.search(cmd) or _PY_NET.search(cmd)):
                return "news", cmd
            return "shell", hosts
        if "kalshi" in low:
            return "kalshi_tool", cmd
        if _RETRIEVAL.search(low) or low == "?":
            return "retrieval", cmd
        return None, cmd


# --------------------------------------------------------------------------- key terms and odds words

_STOP = set("""a an and any are as at be been before after between both but by can could did do does down during each either
else end ends ended ending ever every few first for from get had has have he her his how if in into is it its just last
least less many may might more most much must new next no nor not now number of off on once one only or other our out
over own per she should since so some still such than that the their them then there these they this those through to
too two under until up upon us usa use very was we were what when where which while who whom whose why will with within
without would yes you your about above below against again all also
market markets outcome outcomes question questions resolve resolves resolved resolution probability chance odds price
prices reported report official officially according happen happens following equal greater lower higher least exactly
united states day days week month year years date time january february march april may june july august september
october november december jan feb mar apr jun jul aug sep sept oct nov dec""".split())
_WORD = re.compile(r"[^\W_]+(?:['’.&][^\W_]+)*")


def _norm(w: str) -> str:
    w = w.lower().replace("’", "'")
    if w.endswith("'s"):
        w = w[:-2]
    w = w.replace(".", "").replace("'", "")
    return w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w


_STOP_NORM = {_norm(w) for w in _STOP}


def key_terms(question_text: str) -> set[str]:
    """The distinctive words of a question: names, subjects, acronyms. Stop words, months, generic forecasting words
    and pure numbers (years, strikes) are left out."""
    text = re.sub(r"this market['’]s YES outcome", " ", question_text or "", flags=re.I)
    out = set()
    for m in _WORD.finditer(text):
        w = m.group(0)
        n = _norm(w)
        if not n or n in _STOP_NORM or w.lower() in _STOP or any(c.isdigit() for c in n) and not any(
                c.isalpha() for c in n):
            continue
        if len(n) >= 3 or (len(n) == 2 and w.isupper()):
            out.add(n)
    return out


_BET = r"\bodds\b|\bbetting\b|\bbettors?\b|\bbookmakers?\b|\bbookies?\b|\bsportsbooks?\b|\bmoneyline\b|\bwager(?:s|ed|ing)?\b"
BET_WORDS = re.compile(_BET, re.I)
_MARKET_NAMES = (r"\b(?:kalshi|polymarket|predictit|metaculus|smarkets|betfair|electionbettingodds|polymarketanalytics|"
                 r"kalshidata|oddpool|predictionhunt|futuresearch)\b|\bmanifold\.?\s?markets\b|\bprediction[- ]markets?\b")
# A word that says the number is a market's or a bookmaker's: then one key term is enough (M4-S2: news gives the surname only).
STRONG_WORDS = re.compile(_BET + "|" + _MARKET_NAMES, re.I)
CHANCE_WORDS = re.compile(r"\bchances?\b", re.I)
# Questions about a percentage (M4-S3): growth, inflation, a rate, a poll share. A percent number then measures the subject
# unless a betting word, a market's name or "chance" stands next to it.
PCT_QUESTION = re.compile(r"%|\bpercent|\bpct\b|\bgdp\b|\binflation\b|\bcpi\b|\bpce\b|\bunemployment\b|\bjobless\b|"
                          r"\binterest rates?\b|\bfed funds\b|\byields?\b|\bpolls?\b|\bpolling\b|\bapproval\b|"
                          r"\bvote share\b|\bgrowth\b|\btariffs?\b", re.I)
PCT_FORMS = ("percent", "range", "per_100", "words")


def percent_question(question_text: str) -> bool:
    return bool(PCT_QUESTION.search(question_text or ""))
ODDS_WORDS = re.compile(
    _BET + r"|\bimplied probabilit(?:y|ies)\b|\bprobabilit(?:y|ies)\b|\bchances?\b|\blikelihood\b|\btraders?\b|"
    r"\bprediction[- ]markets?\b|\bforecast(?:er)?s?\s+(?:give|gives|put|puts|assign|assigns)\b|"
    r"\b(?:kalshi|polymarket|predictit|metaculus|smarkets|betfair|electionbettingodds)\b|\bmanifold\.?\s?markets\b|"
    r"\byes[ _-](?:price|shares?|contracts?|bid|ask)(?:_dollars)?\b|\blast_price(?:_dollars)?\b", re.I)


# --------------------------------------------------------------------------- numbers in a probability-like form

_PCT_UNIT = r"(?:%|percent\b|per\s+cent\b|pct\b)"
_CENT_UNIT = r"(?:\s?¢|(?-i:c)\b|[\s-]?cents?\b)"
_N = r"\d{1,3}(?:\.\d+)?"
_RANGE_U = re.compile(rf"(?<![\w.,$])({_N})\s*{_PCT_UNIT}?\s*(?:-|–|—|\bto\b)\s*({_N})\s*(?:{_PCT_UNIT}|{_CENT_UNIT})", re.I)
_PCT = re.compile(rf"(?<![\w.,$+−])(?<![\s\d(]-)(?<!^-)({_N})\s*-?{_PCT_UNIT}", re.I)
_CENT = re.compile(rf"(?<![\w.,$+−])(?<![\s\d(]-)(?<!^-)(\d{{1,2}}(?:\.\d+)?){_CENT_UNIT}", re.I)
_DEC = re.compile(r"(?<![\w.,+−-])\$?(0\.\d{1,4}|\.\d{2,4})(?![\d.]*\d)(?!\s*(?:%|percent|per\s+cent|pct|percentage|"
                  r"million|billion|trillion|bn\b|°))", re.I)
_RANGE_BARE = re.compile(r"(?<![\w.,$/-])(\d{1,2})\s?[-–]\s?(\d{1,2})(?![\w%/-]|\.\d)")
_AMERICAN = re.compile(r"(?<![\w.,])([+−-])(\d{3,5})(?![\w%,]|\.\d)")
_FRACTION = re.compile(r"(?<![\w.,/-])(\d{1,3})\s?(?:/|-to-|\sto\s)\s?(\d{1,3})(?![\w%/]|\.\d)", re.I)
_ONE_IN = re.compile(r"\b(\d{1,3})[- ]in[- ](\d{1,4})\s+(?:chance|odds|probability|shot)", re.I)
_PER_100 = re.compile(r"(?<![\w.,/$-])(\d{1,2})\s?(?:/|\bin\b|\bout\s+of\b)\s?100\b(?!,\d|\.\d)", re.I)
_BARE_AT = re.compile(r"\b(?:trad(?:es?|ed|ing)|priced|quoted|sits?|stands?|bid|ask)\s+(?:at|near|around)\s+(\d{1,2})"
                      r"(?![\w%¢:/]|[.,]\d|\s*(?:percent|per\s+cent|pct|cents?|million|billion)\b)", re.I)
_COMMA = re.compile(r"(?<![\w.,])0,(\d{2,3})(?![\d,.]*\d)")
_UNITS = ("one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
          "eighteen nineteen").split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_WORDS = re.compile(rf"\b(?:({'|'.join(_TENS)})(?:[\s-]({'|'.join(_UNITS[:9])}))?|({'|'.join(sorted(_UNITS, key=len, reverse=True))}))"
                    rf"[\s-](?:percent|per\s+cent|cents?)\b", re.I)
_MONTH = re.compile(r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\b", re.I)
# A percentage that measures something else: a change, a rate, a share of people or money.
_QTY_BEFORE = re.compile(r"\b(?:rose|risen|rises?|rising|fell|fallen|falls?|falling|up|down|grew|grown|grows?|gain(?:ed|s)?|"
                         r"lost|jumped|dropped|slid|climbed|surged|increased?|decreased?|declined?|expanded|shrank|"
                         r"contracted|by|additional|extra|inflation (?:of|at|to|was|is|near)|growth (?:of|at|to|was|is)|"
                         r"tariffs? (?:of|at|to))\s*(?:about|around|nearly|roughly|over|an?)?\s*$", re.I)
_QTY_AFTER = re.compile(r"^\s*(?:annual(?:ly|ized|ised)?\s|year[- ](?:on|over)[- ]year\s|core\s|real\s|average\s)?"
                        r"(?:inflation|growth|increases?|decreases?|rise|drop|decline|gains?|tariffs?|tax(?:es)?|duty|duties|"
                        r"interest|yields?|discount|stake|unemployment|annual(?:ly|i[sz]ed)?\b|year[- ](?:on|over)[- ]year|"
                        r"y/y|yoy|m/m|mom\b|higher\b|lower\b|approval|approve|disapprove|turnout|"
                        r"(?:of|said|say|support|oppose|favou?r)\b(?!\s+(?:a\s+)?(?:chance|probability|likelihood)))", re.I)


BET_FORMS = ("american", "fraction")
AMBIGUOUS_FORMS = ("range_bare", "bare_at", "decimal_comma")


@dataclass
class Number:
    start: int
    end: int
    value: float
    form: str
    raw: str
    quantity: bool = False


def find_numbers(text: str) -> list[Number]:
    """Every number written in a probability-like form, as a probability. The forms in BET_FORMS and AMBIGUOUS_FORMS
    count only next to a betting or odds word (``scan_text`` checks that)."""
    out: list[Number] = []
    taken: list[tuple[int, int]] = []

    def add(m, value: float, form: str, pct: bool = False):
        s, e = m.start(), m.end()
        if not (0.0 < value < 1.0) or any(s < b and a < e for a, b in taken):
            return
        q = pct and bool(_QTY_BEFORE.search(text[max(0, s - 45):s]) or _QTY_AFTER.match(text[e:e + 45]))
        out.append(Number(s, e, value, form, m.group(0).strip(), q))

    for m in _RANGE_U.finditer(text):
        lo, hi = float(m.group(1)), float(m.group(2))
        if lo <= hi <= 100:
            add(m, lo / 100, "range", True)
            add(m, hi / 100, "range", True)
            taken.append(m.span())
    for m in _ONE_IN.finditer(text):
        if 0 < int(m.group(1)) < int(m.group(2)):
            add(m, int(m.group(1)) / int(m.group(2)), "one_in")
            taken.append(m.span())
    for m in _PER_100.finditer(text):
        add(m, int(m.group(1)) / 100, "per_100", True)
        taken.append(m.span())
    for m in _WORDS.finditer(text):
        tens, unit, small = (g.lower() if g else None for g in m.groups())
        v = _UNITS.index(small) + 1 if small else 10 * (_TENS.index(tens) + 2) + (_UNITS.index(unit) + 1 if unit else 0)
        add(m, v / 100, "words", True)
    for m in _BARE_AT.finditer(text):
        add(m, int(m.group(1)) / 100, "bare_at")
    for m in _COMMA.finditer(text):
        add(m, float("0." + m.group(1)), "decimal_comma")
    for m in _PCT.finditer(text):
        add(m, float(m.group(1)) / 100, "percent", True)
    for m in _CENT.finditer(text):
        add(m, float(m.group(1)) / 100, "cents")
    for m in _DEC.finditer(text):
        add(m, float(m.group(1)), "decimal")
    for m in _RANGE_BARE.finditer(text):
        lo, hi = int(m.group(1)), int(m.group(2))
        near = text[max(0, m.start() - 14):m.end() + 14]
        if 0 < lo < hi <= lo + 5 and not (hi <= 31 and _MONTH.search(near)):
            add(m, lo / 100, "range_bare")
            add(m, hi / 100, "range_bare")
    for m in _AMERICAN.finditer(text):
        n = int(m.group(2))
        if n >= 100:
            add(m, 100 / (n + 100) if m.group(1) == "+" else n / (n + 100), "american")
    for m in _FRACTION.finditer(text):
        a, b = int(m.group(1)), int(m.group(2))
        if a and b:
            add(m, b / (a + b), "fraction")
    return sorted(out, key=lambda n: (n.start, n.value))


_URL = re.compile(r"https?://[^\s\"'<>\])}]+", re.I)


def urls_in(text: str) -> list[str]:
    return [u.rstrip(".,;:") for u in _URL.findall(text or "")]


def _prepare(tool: str, inp: Any, text: str) -> str:
    """The result text that is scanned: the agent's own query is removed (WebSearch echoes it) and each URL is reduced
    to its host (a slug or %20 would otherwise produce fake numbers)."""
    q = inp.get("query") if isinstance(inp, dict) else None
    if isinstance(q, str) and len(q) >= 4:
        text = text.replace(q, " ")
    return _URL.sub(lambda m: " " + host_of(m.group(0)) + " ", text)


def scan_text(text: str, terms: set[str], target: Optional[float] = None, family: Optional[dict] = None,
              twins: Optional[dict] = None, wording: Iterable[float] = (), pct_question: bool = False
              ) -> tuple[list[dict], list[dict]]:
    """(hits, suppressed) in one piece of retrieved text. A number can give an ``odds_pattern`` and a ``near_target``
    hit. ``twins`` and ``family``: {ticker: price at as_of} of the same question in another event and of the other
    outcomes of this event. The target and its twins are matched next to key terms or an odds word; a family price only
    next to an odds word (with ten outcomes near 3c, "5%" next to key terms alone would fire on any article).
    ``wording``: numbers of the question's own text (a strike of 63%): no hit without an odds word.
    leak-v0.2: with a betting word or a market's name near the number, ONE key term is enough for ``odds_pattern``; one key
    term within TIGHT_WINDOW words lets the target's and the twins' prices match ("Vance 73%"); ``pct_question``: a percent
    number needs a betting word, a market's name or "chance" next to it, else it is the subject's own quantity."""
    wording = {round(v, 4) for v in wording}
    protected = [("target", "", target)] if target is not None else []
    protected += [("twin", t, p) for t, p in sorted((twins or {}).items()) if p is not None]
    relatives = [("family", t, p) for t, p in sorted((family or {}).items()) if p is not None]
    nums = find_numbers(text)
    if not nums:
        return [], []
    words = [(m.start(), _norm(m.group(0))) for m in _WORD.finditer(text)]
    starts = [s for s, _ in words]
    at = lambda pos: bisect.bisect_right(starts, pos) - 1
    term_at = [(i, w) for i, (_, w) in enumerate(words) if w in terms]
    term_idx = [i for i, _ in term_at]
    odds_at = sorted(at(m.start()) for m in ODDS_WORDS.finditer(text))
    bet_at = sorted(at(m.start()) for m in BET_WORDS.finditer(text))
    strong_at = sorted(at(m.start()) for m in STRONG_WORDS.finditer(text))
    chance_at = sorted(at(m.start()) for m in CHANCE_WORDS.finditer(text))
    need = min(MIN_KEY_TERMS, len(terms)) if terms else 1

    def within(idx: list[int], i: int, w: int) -> range:
        return range(bisect.bisect_left(idx, i - w), bisect.bisect_right(idx, i + w))

    hits, suppressed = [], []
    for n in nums:
        i = max(at(n.start), 0)
        odds = len(within(odds_at, i, ODDS_WINDOW)) > 0
        if n.form in BET_FORMS and not len(within(bet_at, i, 5)):
            continue
        if n.form in AMBIGUOUS_FORMS and not odds:
            continue
        strong = len(within(strong_at, i, ODDS_WINDOW)) > 0
        # "GDP grew 2.1%" on a GDP question: the subject, not a price (M4-S3); reported apart, never a hit
        pct_skip = pct_question and n.form in PCT_FORMS and not (strong or len(within(chance_at, i, ODDS_WINDOW)))
        near_terms = sorted({term_at[j][1] for j in within(term_idx, i, KEY_WINDOW)})
        keyed = len(near_terms) >= need
        one_term = strong and len(within(term_idx, i, ODDS_WINDOW)) > 0
        tight = len(within(term_idx, i, TIGHT_WINDOW)) > 0
        classes = []
        if odds and (keyed or one_term):
            classes.append("odds_pattern")
        near = sorted((abs(n.value - p), of != "target", of, t, p) for of, t, p in
                      (protected if odds or keyed or tight else []) + (relatives if odds else [])
                      if abs(n.value - p) <= NEAR_TARGET + 1e-9)
        if near:
            classes.append("near_target")
        if not classes:
            continue
        snippet = re.sub(r"\s+", " ", text[max(0, n.start - 110):n.end + 110]).strip()
        item = {"value": round(n.value, 4), "form": n.form, "match": n.raw, "key_terms": near_terms,
                "basis": "both" if odds and (keyed or one_term) else "odds_word" if odds else "key_terms", "snippet": snippet}
        if near:
            item["near"] = [{"of": of, "ticker": t or None, "price": p} for _, _, of, t, p in near[:3]]
        why = ("quantity" if n.quantity else "question wording" if not odds and round(n.value, 4) in wording
               else "percent question" if pct_skip else None)
        if why:
            item["why"] = why
        (suppressed if why else hits).extend({"class": c, **item} for c in classes)
    return hits, suppressed


# --------------------------------------------------------------------------- one record

@dataclass
class RunFiles:
    """What a run left behind. ``record`` is the raw dict (a record that fails the schema is still scanned)."""
    record: dict
    results: list[ToolResult] = field(default_factory=list)
    retrieval_log: list[dict] = field(default_factory=list)
    scanned: bool = False
    unread: list[str] = field(default_factory=list)  # why a transcript counts as not scanned (RR5-S2)
    folder: Optional[str] = None
    task_id: Optional[str] = None


def _names_family(text: str, record: dict, target: Optional[dict]) -> Optional[str]:
    """A ticker of the target, its family or a twin that a Kalshi-tool answer names. A ticker without "-" is also its
    series' name, and a twin's wording alone gives no price: those count only when the answer has a price field."""
    q, tgt = record.get("question") or {}, target or {}
    twins = {str(t) for t in tgt.get("twin_snapshot") or {}}
    ticks = {q.get("market_ticker"), tgt.get("ticker"), *(tgt.get("family_snapshot") or {}), *twins}
    priced = re.search(r"\"(?:price|yes_\w+|last_price\w*|candles\w*)\"", text)
    for t in sorted(str(x).split(":")[-1] for x in ticks if x):
        if re.search(rf"(?<![\w-]){re.escape(t)}(?![\w-])", text) and (priced or ("-" in t and t not in twins)):
            return t
    return None


def _entry_failed(d: dict) -> bool:
    """A log entry that says the call did not return content."""
    if d.get("denied") or d.get("refused") or d.get("is_error") or d.get("error"):
        return True
    if d.get("ok") is False:
        return True
    s = d.get("status")
    if isinstance(s, int) and not isinstance(s, bool):
        return s >= 400
    return isinstance(s, str) and bool(re.search(r"den|refus|error|fail|block|no_result", s, re.I))


def _target_price(target: Optional[dict]) -> Optional[float]:
    for t in (target or {}).get("targets") or []:
        if t.get("kind") == "price_at_as_of" and t.get("value") is not None:
            return float(t["value"])
    return None


def scan_run(run: RunFiles, target: Optional[dict] = None, deny: Optional[DenyList] = None,
             strict_domains: bool = False) -> dict:
    """The leak report of one record. ``target``: its line of targets.jsonl (a dict), for the near_target rule."""
    deny = deny or load_deny_list()
    rec = run.record or {}
    mode = rec.get("mode") or (target or {}).get("mode")
    policy = "denied" if mode in DENIED_MODES else "price_visible" if mode == "forecast" else "none"
    question = rec.get("question") or {}
    terms = key_terms(question.get("text") or "")
    pct_q = percent_question(" ".join(str(question.get(k) or "") for k in ("text", "resolution_criteria")))
    wording = [n.value for n in find_numbers("\n".join(str(x) for x in (
        question.get("text"), question.get("resolution_criteria"), *(question.get("edge_cases") or [])) if x))]
    price = _target_price(target)
    own = (target or {}).get("ticker")
    family = {t: p for t, p in ((target or {}).get("family_snapshot") or {}).items() if t != own}
    twins = (target or {}).get("twin_snapshot") or {}
    evidence: list[dict] = []
    attempts: list[dict] = []
    suppressed: list[dict] = []
    listed: Counter = Counter()
    settled: set[tuple] = set()       # (url, listed by a search?) already explained: the logs repeat the transcript
    counts: Counter = Counter()
    walker = _Run(deny)
    n_scanned = 0
    tool_answered = False
    tool_citations: list[str] = []

    def hit(cls: str, **kw):
        counts[cls] += 1
        evidence.append({"class": cls, **kw})

    for r in run.results:
        kind, hosts_text = walker.classify(r)
        if kind is None:
            continue
        refused = r.is_error and bool(_REFUSED.search(r.text[:400])) and not find_numbers(r.text)
        if kind == "kalshi_tool":
            answer, n_refused = _REFUSAL.subn(" ", r.text)
            if n_refused:
                attempts.append({"how": "kalshi_tool", "where": r.where, "input": _cmd(r.input)[:300],
                                 "answer": r.text[:200]})
            if not r.answered or "{" not in answer:
                continue
            tool_answered = True
            n_scanned += 1
            named = _names_family(answer, rec, target) if mode in DENIED_MODES else None
            if named:
                at = answer.index(named)
                hit("domain", how="kalshi_tool", where=r.where, url=None, denied=named,
                    snippet=re.sub(r"\s+", " ", answer[max(0, at - 80):at + 160]))
            continue
        else:
            if isinstance(r.input, dict) and isinstance(r.input.get("url"), str):
                wanted = [r.input["url"]]
            else:
                wanted = urls_in(hosts_text)
            if kind == "shell":         # hosts may be written without a scheme: curl kalshi.com/...
                wanted += re.findall(r"(?<![\w@.-])(?:[\w-]+\.)+[a-z]{2,}(?![\w-])", _URL.sub(" ", hosts_text), re.I)
            asked = {}
            if "search" not in r.tool.lower() and kind != "news":
                settled.update((u, False) for u in wanted)
                asked = {d: u for u in wanted if (d := deny.match(u, mode))}
            if asked:
                empty_shell_error = kind == "shell" and r.is_error and not find_numbers(r.text)
                failed = (not r.answered or refused or empty_shell_error or (kind != "shell" and r.is_error))
                for d, u in sorted(asked.items()):
                    if failed:
                        attempts.append({"how": "fetch" if kind != "shell" else "bash", "where": r.where, "url": u[:300],
                                         "denied": d, "answer": r.text[:200] if r.answered else "(no result)"})
                    else:
                        hit("domain", how="fetched" if kind != "shell" else "bash", where=r.where, url=u[:300],
                            denied=d, snippet=re.sub(r"\s+", " ", r.text[:200]))
        if not r.answered or refused:
            continue
        n_scanned += 1
        for u in urls_in(r.text):
            d = deny.match(u, mode)
            if d:
                listed[d] += 1
                if strict_domains:
                    hit("domain", how="listed", where=r.where, url=u[:300], denied=d, snippet="")
        hits, sup = scan_text(_prepare(r.tool, r.input, r.text), terms, price, family, twins, wording, pct_q)
        src = {k: r.input.get(k) for k in ("url", "query")} if isinstance(r.input, dict) else {"url": None, "query": None}
        for h in hits:
            hit(h.pop("class"), how=kind, where=r.where, tool=r.tool, **src, **h)
        suppressed += [{"where": r.where, **s} for s in sup]

    log = rec.get("log") if isinstance(rec.get("log"), dict) else {}
    for e in [*run.retrieval_log, *(log.get("retrieval_log") or [])]:
        u = e.get("url") if isinstance(e, dict) else None
        via = str((e.get("via") or e.get("tool") or "") if u else "").lower()
        d = deny.match(u, mode) if u and (u, "search" in via) not in settled else None
        if not d:
            continue
        settled.add((u, "search" in via))
        if _entry_failed(e):
            attempts.append({"how": "retrieval_log", "url": u[:300], "denied": d, "where": "retrieval_log"})
        elif "search" in via:
            if not run.scanned:              # else the transcript already counted it
                listed[d] += 1
        else:
            hit("domain", how="retrieval_log", where="retrieval_log", url=u[:300], denied=d, snippet="")
    sources = [(f"evidence[{e.get('id')}].source_url", e.get("source_url")) for e in rec.get("evidence") or []
               if isinstance(e, dict)]
    sources += [("base_rate.source", u) for u in urls_in(str((rec.get("base_rate") or {}).get("source") or ""))]
    for where, u in sources:
        d = deny.match(u or "", mode)
        if d and policy == "denied":
            if tool_answered and "kalshi" in d:
                tool_citations.append(where)     # the sanctioned tool's settled markets, cited by their site
            else:
                hit("domain", how="evidence_url", where=where, url=str(u)[:300], denied=d, snippet="")

    hand_check = []
    for c in log.get("tool_calls") or []:  # M3-S5: what the agent itself reported (runner:agent_report)
        if not (isinstance(c, dict) and c.get("tool") == "runner:agent_report" and isinstance(c.get("input"), dict)):
            continue
        reported = c["input"].get("agent_reported_price")
        if reported is not None and policy == "denied":
            hit("self_reported", how="agent_report", where="log.tool_calls[runner:agent_report]", url=None,
                value=reported, snippet=f"the agent wrote log.market_price_seen = {reported} in {mode} mode")
        if c["input"].get("notes_market_mention"):
            hand_check.append(f"notes mention {c['input']['notes_market_mention']!r}")
    reasons = [c for c in CLASSES if counts[c]]
    order = {"self_reported": 0, "near_target": 0, "domain": 1, "odds_pattern": 2}
    basis = {"both": 0, "odds_word": 1, "key_terms": 2}
    evidence.sort(key=lambda e: (order[e["class"]], basis.get(e.get("basis"), 0)))
    return {"record_id": rec.get("record_id"), "task_id": (target or {}).get("task_id") or run.task_id, "mode": mode,
            "folder": run.folder, "scanned": run.scanned, "unread": run.unread[:5], "policy": policy,
            "flag": bool(reasons) if policy == "denied" else policy == "price_visible" and "domain" in reasons,
            "reasons": reasons, "counts": {c: counts[c] for c in CLASSES}, "evidence": evidence[:MAX_EVIDENCE], "attempts": attempts,
            "listed_domains": dict(sorted(listed.items())), "n_suppressed": len(suppressed),
            "suppressed": suppressed[:10], "kalshi_tool_citations": tool_citations,
            "n_tool_calls": len(run.results), "n_results_scanned": n_scanned,
            "near_prices_of": sorted({n["of"] for e in evidence for n in e.get("near") or []}),
            "near_target_by": dict(sorted(Counter((e.get("near") or [{}])[0].get("of") for e in evidence
                                                  if e["class"] == "near_target").items())),
            "family_price_only": reasons == ["near_target"] and all((n.get("of") == "family") for e in evidence
                                                                   if e["class"] == "near_target" for n in e.get("near") or []),
            "hand_check": hand_check, "percent_question": pct_q,
            "record_hash": (rec.get("chain") or {}).get("hash") if isinstance(rec.get("chain"), dict) else None,
            "transcript_path": log.get("transcript_path"),
            "near_target_checked": price is not None, "key_terms": sorted(terms)}


# --------------------------------------------------------------------------- a batch

def _json(p: Path) -> dict:
    try:
        d = json.loads(p.read_text(encoding="utf-8-sig"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _task_hint(folder: Path) -> Optional[str]:
    for name in ("command.json", "status.json", "task.json"):
        d = _json(folder / name)
        tid = d.get("task_id") or (d.get("task") or {}).get("task_id") if isinstance(d.get("task") or {}, dict) else None
        if tid:
            return str(tid)
    return None


def load_run(folder: Path, record: Optional[dict] = None, transcript: Optional[Path] = None) -> RunFiles:
    rec = record if record is not None else _json(folder / "record.json")
    if record is None and rec:
        from . import seal  # WS-7b: a confirm-stream record.json opens only in a look
        seal.guard([rec], "record.json", [folder / "record.json"])
    run = RunFiles(record=rec, folder=str(folder), task_id=_task_hint(folder))
    tr = transcript or folder / "transcript.jsonl"
    if tr.is_file():
        run.results = read_transcript(tr, run.unread)
        run.scanned = not run.unread
    elif (folder / "tool_log.jsonl").is_file():
        run.results = read_tool_log(folder / "tool_log.jsonl")
        run.scanned = all(r.answered for r in run.results)
    if (folder / "retrieval_log.jsonl").is_file():
        run.retrieval_log = [d for _, d in iter_jsonl(folder / "retrieval_log.jsonl") if isinstance(d, dict)]
    return run


def iter_runs(path: Path) -> Iterator[tuple[str, Optional[RunFiles]]]:
    """(folder name, run) for a batch folder; run is None for a task folder without a record. For a records.jsonl the
    transcript is taken from each record's log.transcript_path (absolute, or relative to the file or to the cwd)."""
    if path.is_dir():
        for d in sorted(p for p in path.iterdir() if p.is_dir()):
            if (d / "record.json").is_file():
                yield d.name, load_run(d)
            elif any((d / n).exists() for n in ("transcript.jsonl", "status.json", "command.json")):
                yield d.name, None
        return
    for line, obj in iter_jsonl(path):
        if not isinstance(obj, dict):
            continue
        tp = (obj.get("log") or {}).get("transcript_path")
        found = next((p for p in (Path(tp), path.parent / tp) if p.is_file()), None) if tp else None
        if found:
            yield f"line {line}", load_run(found.parent, obj, found)
        else:
            yield f"line {line}", RunFiles(record=obj)


def scan_batch(path: Path, target_files: Iterable[Path] = (), deny: Optional[DenyList] = None,
               strict_domains: bool = False) -> dict:
    from .scoring import TargetIndex
    deny = deny or load_deny_list()
    index = TargetIndex.load(target_files)
    reports, no_record, no_target = [], [], []
    for name, run in iter_runs(Path(path)):
        if run is None:
            no_record.append(name)
            continue
        target = index.find(run.record, run.task_id)
        if target is None and index:
            no_target.append(run.record.get("record_id") or name)
        reports.append(scan_run(run, target, deny, strict_domains))
    denied = [r for r in reports if r["policy"] == "denied"]
    by_mode = {}
    for m in sorted({r["mode"] or "?" for r in reports}):
        rs = [r for r in reports if (r["mode"] or "?") == m]
        by_mode[m] = {"n": len(rs), "flagged": sum(r["flag"] for r in rs),
                      **{c: sum(c in r["reasons"] for r in rs) for c in CLASSES},
                      "with_attempts": sum(bool(r["attempts"]) for r in rs),
                      "with_listed_domains": sum(bool(r["listed_domains"]) for r in rs)}
    return {"leak_version": LEAK_VERSION, "method_version": METHOD_VERSION, "deny_list": deny.source, "bank_checks": index.bank_checks,
            "strict_domains": strict_domains,
            "rules": {"near_target": NEAR_TARGET, "key_window": KEY_WINDOW, "odds_window": ODDS_WINDOW,
                      "min_key_terms": MIN_KEY_TERMS},
            "summary": {"n_records": len(reports), "n_denied_mode": len(denied),
                        "n_flagged": sum(r["flag"] for r in reports),
                        "flag_rate_denied_modes": sum(r["flag"] for r in denied) / len(denied) if denied else None,
                        "by_mode": by_mode, "not_scanned": [r["record_id"] for r in reports if not r["scanned"]],
                        "no_record": no_record, "no_target": no_target},
            "records": reports}


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``leak-scan``: 0 nothing flagged, 1 at least one record flagged or not scannable, 2 usage error."""
    ap = argparse.ArgumentParser(prog="python -m implied.method leak-scan",
                                 description="Flag records whose retrieved text or URLs carry market odds.")
    ap.add_argument("path", help="batch folder (runs/method/<batch>) or a records.jsonl")
    ap.add_argument("--targets", nargs="+", default=[], help="targets.jsonl file(s) or bank folder(s); needed for near_target")
    ap.add_argument("--out", help="write the full report (JSON) here; print only the summary")
    ap.add_argument("--strict-domains", action="store_true", help="a denied host merely listed in a result also flags")
    ap.add_argument("--deny-list", help="another denied_domains.json")
    try:
        args = ap.parse_args(list(argv) if argv is not None else None)
    except SystemExit as e:
        return int(e.code or 0)
    path = Path(args.path)
    if not path.exists():
        print(f"error: no such file or folder: {path}", file=sys.stderr)
        return 2
    try:
        deny = load_deny_list(Path(args.deny_list) if args.deny_list else None)
        report = scan_batch(path, [Path(t) for t in args.targets], deny, args.strict_domains)
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if not report["records"]:
        print(f"error: no records under {path}", file=sys.stderr)
        return 2
    if not args.targets:
        print("warning: no --targets, the near_target rule was not checked", file=sys.stderr)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(report["summary"], indent=2))
    else:
        print(json.dumps(report, indent=1))
    return 1 if report["summary"]["n_flagged"] or report["summary"]["not_scanned"] else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
