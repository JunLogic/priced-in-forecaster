"""The ``explain-v1`` view (docs/method/EXPLAIN_SPEC.md): one plain JSON structure for the report page, and its arithmetic.

    build_view(record, result, pack, story=None, judgement=None) -> view

* Numbers come from code: every part's p, q, the running totals, "without this step", the range and the gap split are
  computed here from the starting points and the strengths (``log_lr``) and nothing else.
* Sentences come from the judgement (v0.4: ``name``, ``learned``, ``why`` per item, ``because``, ``would_change``, ``unknowns``)
  or, for an old record, from a ``story`` overlay with the same words; without either the record's own claim and reason are
  shown, with the internal codes taken out (``plain``).
* A story: {"items": {id: {"name", "learned", "why", "claim" (the expert table's words), "part", "source_label", "note"}}, "order": [ids], "start": {part id or
  "": {"sentence"}}, "because", "would_change": [...], "unknowns": [str or {"title", "text"}], "notice" (hidden while a reader makes a
  forecast first), "fact" (always visible, so it must not lean or give a number), "label",
  "structure_note", "same_question_market": "m1"}. All keys are optional. It cannot change a number.

A v0.4 record (``schema.PartsRecord``, method-v0.6) carries its own breakdown (``decomposition.sub_questions[].start``), the words of
each item and ``record.story``; precedence is story overlay, then record, then judgement.

View keys beyond the spec: ``start.own_lo``/``own_hi`` (the start's own interval; ``lo``/``hi`` are the ones the range uses,
widened when the start is weak), and per step ``whole`` [from, to], ``link`` [from, to] and ``without``.

``ARITH_JS`` mirrors the arithmetic for the page; tests/method/test_explain.py runs both and compares them.
"""

from __future__ import annotations

import json
import math
import re
from datetime import date
from typing import Optional, Sequence
from urllib.parse import urlparse

import numpy as np

from .counts import OWN_NOTE, thin_pool
from .market import _strike_value
from ..arithmetic import clip, expit, logit
from .odds_seen import told

__all__ = ["ARITH_JS", "VIEW_VERSION", "build_view", "combine", "part_p", "whole_q", "running", "without", "sensitivity",
           "gap_shares", "odds_words", "answer_words", "pct_text", "strength_words", "plain", "stray_numbers", "CHOICES"]

VIEW_VERSION = "explain-v1"
WEAK_WIDEN = 0.7           # log-odds each way beyond a weak start's own interval
STRENGTHS = (0.5, 1.0, 1.5)
CHOICES = (-0.9, -0.4, -0.15, 0.0, 0.15, 0.4, 0.9)
CHOICE_WORDS = ("strongly No", "somewhat No", "slightly No", "no effect", "slightly Yes", "somewhat Yes", "strongly Yes")
KINDS = {"product": "chain", "sum_exclusive": "routes"}
Q_CAP = 1.0 - 1e-6

# ------------------------------------------------------------------ arithmetic
# A question is (kind, parts); a part is (start in log-odds, [strength, ...]); an off step has strength 0.
_X, _W = np.polynomial.legendre.leggauss(32)
NODES = [((float(x) + 1) / 2, float(w) / 2) for x, w in zip(_X, _W)]  # on [0, 1]


def part_p(start: float, strengths: Sequence[float]) -> float:
    s = 0.0
    for v in strengths:
        s += float(v)
    return clip(expit(start + s))


def combine(kind: str, ps: Sequence[float]) -> float:
    if kind == "chain":
        out = 1.0
        for p in ps:
            out *= p
        return clip(out)
    if kind == "routes":
        out = 0.0
        for p in ps:
            out += p
        return clip(out)
    if len(ps) != 1:
        raise ValueError(f"a {kind} question has one part, not {len(ps)}")
    return ps[0]


def whole_q(kind: str, parts: Sequence[tuple]) -> float:
    return combine(kind, [part_p(a, xs) for a, xs in parts])


def running(kind: str, parts: Sequence[tuple]) -> list:
    """[start, after step 1, after step 2, ...] of the whole forecast, steps in the page's order (part by part)."""
    cur = [(a, [0.0] * len(xs)) for a, xs in parts]
    out = [whole_q(kind, cur)]
    for i, (_, xs) in enumerate(parts):
        for k, x in enumerate(xs):
            cur[i][1][k] = float(x)
            out.append(whole_q(kind, cur))
    return out


def without(kind: str, parts: Sequence[tuple]) -> list:
    """The whole forecast with one step off, everything else unchanged; one number per step."""
    out = []
    for i, (_, xs) in enumerate(parts):
        for k in range(len(xs)):
            out.append(whole_q(kind, [(a, [0.0 if (j, m) == (i, k) else y for m, y in enumerate(ys)])
                                      for j, (a, ys) in enumerate(parts)]))
    return out


def sensitivity(kind: str, parts: Sequence[tuple], los: Sequence[float], his: Sequence[float]) -> dict:
    """The forecast over start {lo, p, hi} (all parts together) x strengths {0.5, 1, 1.5}. los, his: probabilities."""
    def at(starts, f):
        return whole_q(kind, [(s, [f * x for x in xs]) for s, (_, xs) in zip(starts, parts)])
    mid = [a for a, _ in parts]
    grid = [[at(st, f) for f in STRENGTHS] for st in ([logit(p) for p in los], mid, [logit(p) for p in his])]
    flat = [v for row in grid for v in row]
    so, st = [row[1] for row in grid], grid[1]
    return {"lo": min(flat), "hi": max(flat), "start_only": [min(so), max(so)], "strength_only": [min(st), max(st)]}


def _slopes(kind: str, ps: Sequence[float], q: float) -> list:
    """d logit(q) / d x_i for every part (the same for its start and each of its steps)."""
    if kind == "chain":
        return [(1.0 - p) / (1.0 - q) for p in ps]
    if kind == "routes":
        return [p * (1.0 - p) / (q * (1.0 - q)) if q < Q_CAP else 0.0 for p in ps]
    return [1.0]


def gap_shares(kind: str, ours: Sequence[tuple], yours: Sequence[tuple]) -> dict:
    """Aumann-Shapley shares of logit(q_yours) - logit(q_ours), in log-odds: {"q0", "q1", "gap", "shares": [[start, step, ...]
    per part], "points": the same in probability}. Straight path from ours to yours; the shares add up to the gap.

    ``points`` rescales every share by (q1 - q0) / gap, so that they add up to the difference people see. Routes whose sum
    reaches 1 on the way have a kink there (``capped``), and just below 1 the path is very steep; the shares are then scaled to the gap."""
    x0 = [[a, *xs] for a, xs in ours]
    x1 = [[a, *xs] for a, xs in yours]
    m0, m1 = [math.fsum(v) for v in x0], [math.fsum(v) for v in x1]
    acc = [0.0] * len(x0)
    for t, w in NODES:
        ps = [clip(expit(a + t * (b - a))) for a, b in zip(m0, m1)]
        for i, s in enumerate(_slopes(kind, ps, combine(kind, ps))):
            acc[i] += w * s
    shares = [[(b - a) * acc[i] for a, b in zip(x0[i], x1[i])] for i in range(len(x0))]
    q0, q1 = whole_q(kind, ours), whole_q(kind, yours)
    gap = logit(q1) - logit(q0)
    total = math.fsum(v for r in shares for v in r)
    capped = kind == "routes" and (q0 >= Q_CAP or q1 >= Q_CAP)
    if kind == "routes" and abs(total) > 1e-12 and abs(total - gap) > 1e-9:  # close to 100% the path is too steep for the nodes
        shares = [[v * gap / total for v in r] for r in shares]
    scale = (q1 - q0) / gap if abs(gap) > 1e-9 else q0 * (1.0 - q0)
    return {"q0": q0, "q1": q1, "gap": gap, "capped": capped, "shares": shares,
            "points": [[v * scale for v in r] for r in shares]}


ARITH_JS = r"""
const P_CLIP = 1e-6, Q_CAP = 1 - 1e-6;
const NODES = __NODES__;
function clip(p) { return Math.min(Math.max(Number(p), P_CLIP), 1.0 - P_CLIP); }
function logit(p) { const c = clip(p); return Math.log(c) - Math.log1p(-c); }
function expit(x) { x = Number(x); if (x >= 0) { return 1.0 / (1.0 + Math.exp(-x)); } const z = Math.exp(x); return z / (1.0 + z); }
function partP(start, xs) { let s = 0.0; for (const v of xs) { s += Number(v); } return clip(expit(start + s)); }
function combine(kind, ps) {
  if (kind === 'chain') { let o = 1.0; for (const p of ps) { o *= p; } return clip(o); }
  if (kind === 'routes') { let o = 0.0; for (const p of ps) { o += p; } return clip(o); }
  return ps[0];
}
function wholeQ(kind, parts) { return combine(kind, parts.map(p => partP(p[0], p[1]))); }
function running(kind, parts) {
  const cur = parts.map(p => [p[0], p[1].map(() => 0.0)]); const out = [wholeQ(kind, cur)];
  parts.forEach((p, i) => p[1].forEach((x, k) => { cur[i][1][k] = Number(x); out.push(wholeQ(kind, cur)); }));
  return out;
}
function without(kind, parts) {
  const out = [];
  parts.forEach((p, i) => p[1].forEach((x, k) => {
    out.push(wholeQ(kind, parts.map((r, j) => [r[0], r[1].map((y, m) => (j === i && m === k) ? 0.0 : y)])));
  }));
  return out;
}
function sensitivity(kind, parts, los, his) {
  const at = (st, f) => wholeQ(kind, parts.map((p, i) => [st[i], p[1].map(x => f * x)]));
  const grid = [los.map(logit), parts.map(p => p[0]), his.map(logit)].map(st => [0.5, 1.0, 1.5].map(f => at(st, f)));
  const flat = grid.flat(), so = grid.map(r => r[1]), sg = grid[1];
  const mm = v => [Math.min(...v), Math.max(...v)];
  return {lo: mm(flat)[0], hi: mm(flat)[1], start_only: mm(so), strength_only: mm(sg)};
}
function slopes(kind, ps, q) {
  if (kind === 'chain') { return ps.map(p => (1.0 - p) / (1.0 - q)); }
  if (kind === 'routes') { return ps.map(p => q < Q_CAP ? p * (1.0 - p) / (q * (1.0 - q)) : 0.0); }
  return [1.0];
}
function gapShares(kind, ours, yours) {
  const x0 = ours.map(p => [p[0], ...p[1]]), x1 = yours.map(p => [p[0], ...p[1]]);
  const sum = v => v.reduce((a, b) => a + b, 0.0);
  const m0 = x0.map(sum), m1 = x1.map(sum), acc = x0.map(() => 0.0);
  for (const [t, w] of NODES) {
    const ps = m0.map((a, i) => clip(expit(a + t * (m1[i] - a))));
    slopes(kind, ps, combine(kind, ps)).forEach((s, i) => { acc[i] += w * s; });
  }
  let shares = x0.map((r, i) => r.map((a, k) => (x1[i][k] - a) * acc[i]));
  const q0 = wholeQ(kind, ours), q1 = wholeQ(kind, yours), gap = logit(q1) - logit(q0);
  const total = sum(shares.flat()), capped = kind === 'routes' && (q0 >= Q_CAP || q1 >= Q_CAP);
  if (kind === 'routes' && Math.abs(total) > 1e-12 && Math.abs(total - gap) > 1e-9) { shares = shares.map(r => r.map(v => v * gap / total)); }
  const scale = Math.abs(gap) > 1e-9 ? (q1 - q0) / gap : q0 * (1.0 - q0);
  return {q0, q1, gap, capped, shares, points: shares.map(r => r.map(v => v * scale))};
}
""".replace("__NODES__", json.dumps(NODES))


# ------------------------------------------------------------------ words
def pct_text(p: float) -> str:
    """A whole-number percentage that never says 0% or 100% about something uncertain."""
    return "less than 1%" if p < 0.005 else "more than 99%" if p >= 0.995 else f"{int(math.floor(100 * p + 0.5))}%"


def odds_words(p: float) -> str:
    if p > 0.5:
        pool = [(1, 2), (3, 5), (2, 3), (3, 4), (4, 5), (5, 6), (9, 10), (19, 20), (49, 50), (99, 100)]
    else:
        pool = [(1, 2), (2, 5), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7), (1, 8), (1, 10), (1, 12), (1, 15), (1, 20), (1, 25), (1, 30),
                (1, 40), (1, 50), (1, 75), (1, 100)]
    if p < 0.008:
        return "less than 1 in 100"
    if p > 0.992:
        return "more than 99 in 100"
    if 0.512 < p < 0.56:
        return "a little better than even"
    exact = [(a, b) for a, b in pool if abs(p - a / b) <= 0.012]
    if exact:
        a, b = min(exact, key=lambda f: abs(p - f[0] / f[1]))
        return f"about {a} in {b}"
    if 0.385 < p < 0.428:
        return f"a little {'more' if p > 0.4 else 'less'} than 2 in 5"
    plainer = [f for f in pool if f not in ((2, 5), (3, 5))]  # "a little more than 1 in 3" is easier than "less than 2 in 5"
    a, b = min(plainer, key=lambda f: abs(p - f[0] / f[1]))
    return f"a little {'more' if p > a / b else 'less'} than {a} in {b}"


def answer_words(p: float) -> str:
    for top, w in ((0.03, "Very unlikely"), (0.07, "Very unlikely, but not impossible"), (0.20, "Unlikely, but quite possible"),
                   (0.40, "Less likely than not, but a real chance"), (0.47, "Slightly less likely than not"),
                   (0.53, "Close to a coin toss"), (0.60, "Slightly more likely than not"), (0.80, "More likely than not"),
                   (0.93, "Likely, but far from certain"), (0.97, "Very likely, but not certain")):
        if p < top:
            return w
    return "Almost certain"


def strength_words(x: float) -> str:
    a = abs(x)
    if a < 0.05:
        return "no effect"
    return ("slightly " if a < 0.25 else "somewhat " if a < 0.6 else "strongly ") + ("Yes" if x > 0 else "No")


_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")


def day(s: Optional[str]) -> str:
    try:
        d = date.fromisoformat(str(s)[:10])
        return f"{d.day} {_MONTHS[d.month - 1]} {d.year}"
    except ValueError:
        return str(s or "")


def _pct_of_price(m) -> str:
    v = 100 * float(m.group(0))
    return f"{v:.0f}%" if abs(v - round(v)) < 1e-9 else f"{v:.1f}%"


def plain(text, names: Optional[dict] = None, prices: bool = False) -> str:
    """A sentence of an old record without the internal codes. ``prices``: 0.945 is a market price here, so it becomes 94.5%."""
    s = re.sub(r"^\s*(?:default|override):\s*", "", str(text or "").strip())
    names = names or {}
    s = re.sub(r"\b([mnw]\d{1,2})\b", lambda m: f"“{names[m.group(1)]}”" if m.group(1) in names else "another item", s)
    s = re.sub(r"(\b0\.\d+ )?\bprior to\b", "before", s)
    s = re.sub(r"\b(the|a|our|this) (0\.\d+|\d+%) prior\b", lambda m: f"{m.group(1)} starting point of {_as_pct(m.group(2))}", s)
    s = re.sub(r"\b(0\.\d+|\d+%) prior\b", lambda m: f"starting point of {_as_pct(m.group(1))}", s)
    s = re.sub(r"\bprior (?=year|month|quarter|week|day)", "previous ", s)
    s = re.sub(r"\b(?:prior|base rate|p0)\b", "starting point", s)
    s = re.sub(r"\blog[_ -]?(?:lr|LR)s?\b", "strength", s)
    s = re.sub(r"\bL1\b", "the format check", s)
    s = re.sub(r"\bliquidity w\b", "liquidity", s)
    s = re.sub(r"(?<![\w'])q(?![\w'])", "the forecast", s)
    s = re.sub(r"\bsibling (?=[\w-]+ market)", "related ", s)
    s = re.sub(r"\bsibling\b", "related market", s)
    s = re.sub(r"\b(?:the )?ladder rungs?\b", "neighbouring markets", s)
    if prices:
        s = re.sub(r"(?<![\d$.+-])0\.\d{2,4}(?!\d|%|\s*(?:percent|percentage|per\b))", _pct_of_price, s)
    return s[:1].upper() + s[1:]


def _as_pct(x: str) -> str:
    return x if x.endswith("%") else f"{100 * float(x):.0f}%"


def stray_numbers(text: str, source: str = "", computed: Sequence[float] = ()) -> list:
    """The probabilities a sentence states that are neither in its source text nor equal (rounded) to a number code computed.
    The number rule of the spec (``sentences``, the one implementation): [] means the sentence may stay."""
    from .sentences import stray
    return stray(text, [source], computed)


# ------------------------------------------------------------------ sources
SITES = {"abc.net.au": "ABC News (Australia)", "afr.com": "Australian Financial Review", "smh.com.au": "Sydney Morning Herald",
         "theage.com.au": "The Age", "theguardian.com": "The Guardian", "reuters.com": "Reuters", "apnews.com": "Associated Press",
         "bbc.com": "BBC", "bbc.co.uk": "BBC", "nytimes.com": "New York Times", "ft.com": "Financial Times", "wsj.com": "Wall Street Journal",
         "bloomberg.com": "Bloomberg", "scmp.com": "South China Morning Post", "sbs.com.au": "SBS News", "news.com.au": "news.com.au",
         "rba.gov.au": "Reserve Bank of Australia", "aph.gov.au": "Parliament of Australia", "theconversation.com": "The Conversation", "aljazeera.com": "Al Jazeera",
         "wikipedia.org": "Wikipedia", "yahoo.com": "Yahoo News", "thenightly.com.au": "The Nightly", "rnz.co.nz": "RNZ", "jamestown.org": "Jamestown Foundation",
         "jamestown.substack.com": "Jamestown Foundation", "foreignpolicy.com": "Foreign Policy", "usni.org": "USNI News", "asa.gov.au": "Australian Submarine Agency",
         "defence.gov.au": "Australian Department of Defence", "globaltimes.cn": "Global Times (Chinese state media)", "theepochtimes.com": "The Epoch Times", "landbridgegroup.com.au": "Landbridge (the company)",
         "thedefensepost.com": "The Defense Post", "taipeitimes.com": "Taipei Times", "straitstimes.com": "The Straits Times", "cnn.com": "CNN", "xinhuanet.com": "Xinhua (Chinese state media)",
         "news.cn": "Xinhua (Chinese state media)", "peoplesdaily.pdnews.cn": "People’s Daily (Chinese state media)", "people.cn": "People’s Daily (Chinese state media)",
         "chinadaily.com.cn": "China Daily (Chinese state media)", "cgtn.com": "CGTN (Chinese state media)", "cctv.com": "CCTV (Chinese state media)", "mofcom.gov.cn": "China’s Ministry of Commerce", "brisbanetimes.com.au": "Brisbane Times", "watoday.com.au": "WAtoday",
         "aap.com.au": "Australian Associated Press", "sbs.com": "SBS News", "thediplomat.com": "The Diplomat", "eastasiaforum.org": "East Asia Forum"}
AGGREGATORS = ("headtopics.com", "archynewsy.com", "newsbreak.com", "biztoc.com", "bignewsnetwork.com", "menafn.com", "upstract.com",
               "ground.news", "newsnow.co.uk", "dailyhunt.in", "worldnews.com")


def _host(url: str) -> str:
    h = (urlparse(str(url or "")).hostname or "").lower()
    return h[4:] if h.startswith("www.") else h


def _site(host: str, table) -> Optional[str]:
    return next((s for s in table if host == s or host.endswith("." + s)), None)


def is_aggregator(url: str) -> bool:
    return _site(_host(url), AGGREGATORS) is not None


def _source(ev: dict, market: Optional[dict], as_of: str) -> tuple:
    """(label, url) for a reader. A market's stored URL is an API address; the reader gets the exchange's own page."""
    url = ev.get("source_url") or ""
    if market is not None or "elections.kalshi.com" in url:
        tick = (market or {}).get("detail", {}).get("ticker") or url.rstrip("/").split("/")[-1]
        series = re.split(r"[-?]", tick)[0].lower()
        return (f"Kalshi, a prediction market; price on {day(as_of)}", f"https://kalshi.com/markets/{series}" if series.startswith("kx") else url)
    h = _host(url)
    k = _site(h, SITES)
    return (SITES[k] if k else h or "source not recorded"), (url if url.startswith("http") and "invalid.example" not in url else None)


def _short(text: str, n: int = 7) -> str:
    w = re.sub(r"\s+", " ", str(text or "")).strip().split(" ")
    return " ".join(w).rstrip(".,;:") if len(w) <= n else " ".join(w[:n]).rstrip(".,;:") + "…"


_REL = re.compile(r'^Related market \([^)]*\): "(?P<t>.+)" trades at (?P<p>[\d.]+) \(', re.S)


def _market_text(ev: dict, mk: Optional[dict]) -> tuple:
    """(name, learned) of a market item without a story, from the code's own claim."""
    m = _REL.match(ev["claim"])
    if m:
        t = re.sub(r"\s*\[(.+?)\]\s*$", r" (\1)", m["t"])
        return _short(t, 9), f"A related prediction market, “{t}”, put it at {_pct_of_price(re.match(r'.*', m['p']))}."
    imp = (mk or {}).get("implied_p")
    if imp is None:
        g = re.search(r"imply P = ([\d.]+)", ev["claim"])
        imp = float(g.group(1)) if g else None
    if imp is not None:
        return "What neighbouring markets imply", f"Prices of markets on neighbouring outcomes of the same event imply about {pct_text(imp)}."
    title = ((mk or {}).get("detail") or {}).get("title")
    if title and "bound" not in ev["claim"]:
        return _short(title, 9), f"A related prediction market, “{title}”."
    return "What a neighbouring market allows", "A market on a neighbouring outcome limits how low or how high this chance can be."


# ------------------------------------------------------------------ the view
def _judged(judgement: Optional[dict]) -> dict:
    """The v0.4 sentences of a judgement in the shape of a story."""
    j = judgement or {}
    items = {}
    for it in j.get("items") or []:
        if isinstance(it, dict) and it.get("id"):
            items[it["id"]] = it
    for k, it in enumerate(j.get("web_items") or [], 1):
        if isinstance(it, dict):
            items[f"w{k}"] = it
    keep = ("name", "learned", "why", "part")
    out = {"items": {i: {k: v[k] for k in keep if v.get(k)} for i, v in items.items()}}
    for k in ("because", "would_change", "unknowns"):
        if j.get(k):
            out[k] = j[k]
    return out


def _category_start(br: dict, pack: dict) -> dict:
    pb = pack.get("base_rate") or {}
    tool = br.get("tool") or {}
    n, k = br.get("n") or tool.get("n"), tool.get("k") if tool.get("k") is not None else pb.get("n_yes")
    ev = pb.get("n_events")
    if ev is None:
        m = re.search(r"in (\d+) events", br.get("computation") or "")
        ev = int(m.group(1)) if m else None
    cis = [c for c in (tool.get("ci95"), tool.get("ci95_event_weighted")) if c]
    p = float(br["p0"])
    lo, hi = min([p] + [c[0] for c in cis]), max([p] + [c[1] for c in cis])
    m = re.search(r"category ([\w &-]+?)(?:,|$)", br.get("reference_class") or "")
    cat = (m.group(1) if m else None) or pack.get("category")
    what = f"settled prediction-market questions about {cat}" if cat and cat != "other" else "settled prediction-market questions"
    if k is not None and n:
        tail = " Questions like this usually end in No." if p < 0.35 else " Questions like this usually end in Yes." if p > 0.65 else \
            " So this alone says little either way."
        s = f"Of {n:,} {what}, {k:,} ended in Yes.{tail}"
    else:
        s = f"This is how often {what} ended in Yes."
    return {"p": p, "own_lo": lo, "own_hi": hi, "weak": True, "kind": "category", "sentence": s,
            "source_label": f"Our own count of settled markets{', up to ' + day(br['source_published_at']) if br.get('source_published_at') else ''}",
            "source_url": None, "n": n, "k": k, "n_events": ev, "category": cat}


NOT_COUNTED = re.compile(r"Not counted: (?=the AI model)")  # the reader of the short list has to see this too, not the sentence that caused it


def _start(raw: dict, fallback_p: float, as_of: str = "") -> dict:
    p = float(raw.get("p", fallback_p))
    s = {k: raw.get(k) for k in ("kind", "sentence", "source_label", "source_url", "n", "k", "n_events", "category", "published_at", "note", "widen", "rule", "cases", "pages", "counts")}
    if "elections.kalshi.com" in (s["source_url"] or ""):
        s["source_url"] = _source({"source_url": s["source_url"]}, None, as_of)[1]
    elif s["source_url"] and s["source_label"] in _host(s["source_url"]):  # a bare domain: the page may know the outlet's name
        s["source_label"] = _source({"source_url": s["source_url"]}, None, as_of)[0]
    lo, hi = raw.get("lo"), raw.get("hi")
    s.update(p=p, own_lo=min(p, p if lo is None else float(lo)), own_hi=max(p, p if hi is None else float(hi)),
             weak=bool(raw.get("weak")), kind=s["kind"] or "judgement", sentence=s["sentence"] or "This starting point is our own judgement.")
    if not s["weak"] and (thin := thin_pool(s.get("counts") or [])):  # a record from before harness-v0.4.5
        s.update(weak=True, note=" ".join(x for x in (s.get("note"), thin) if x))
    return s


def own_step(p: dict, raw: dict, as_of: str) -> dict:
    """The subject's own record as the first step of its part (harness-v0.4.13). The saved start already holds it; on the page the part begins where it would without the
    record, and the record moves it to the saved start. The sum is the same, and a reader can see, weigh and drop the record like any other step."""
    cs, x = raw["counts"], _start(raw, 0.5, as_of)
    own, base = expit(sum(logit(c["p"]) for c in cs) / len(cs)), raw["without"]["p"]
    more = f" A second, separate search with its own list gives {cs[1]['k']} of {cs[1]['n']}." if len(cs) > 1 else ""
    return {"id": f"own-{p['id']}", "name": "What the same actor did before", "learned": cs[0]["sentence"] + more,
            "why": "Someone who has done the same thing several times may well do it again" if own > base else "It did this before, but less often than our first start assumes",
            "log_lr": logit(raw["p"]) - logit(base), "on": True, "kind": "record", "source_url": x["source_url"], "source_label": x["source_label"], "published_at": x["published_at"], "weak_source": False,
            "note": f"This record alone would say {pct_text(own)}, our first start says {pct_text(base)}. Each gets half of the say. {OWN_NOTE.split('. ')[0]}.{(raw.get('note') or '').removeprefix(OWN_NOTE)}",
            **{k: raw.get(k) for k in ("cases", "rule", "pages")}, "counts": cs}


def _widen(s: dict) -> dict:
    w = max(WEAK_WIDEN, float(s.get("widen") or 0.0)) if s["weak"] else 0.0
    s["lo"], s["hi"] = expit(logit(s["own_lo"]) - w), expit(logit(s["own_hi"]) + w)
    return s


def _days_old(pub, as_of) -> Optional[int]:
    try:
        return (date.fromisoformat(str(as_of)[:10]) - date.fromisoformat(str(pub)[:10])).days
    except ValueError:
        return None


def _count(n: int) -> str:
    return ("No", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine")[n] if n < 10 else str(n)


def _span(d: int) -> str:
    return f"{d} days" if d < 60 else f"{round(d / 30.4)} months"


def code_unknowns(parts: list, pack: dict, as_of: str, mk: dict, n_shared: int = 0) -> list:
    """What code can see is missing or weak, in plain words."""
    out = []
    add = lambda title, text: out.append({"title": title, "text": text, "from": "code"})  # noqa: E731
    many = len(parts) > 1
    for p in parts:
        s = p["start"]
        if not s["weak"]:
            continue
        where = f" for “{p['name']}”" if many else ""
        if s.get("note"):
            bits = plain(s["note"])
            bits += "" if bits.endswith((".", "!", "?")) else "."
        elif s["kind"] == "category":
            bits = f"It counts settled questions on the same broad subject{' (' + s['category'] + ')' if s.get('category') else ''}, not cases like this one."
            if s.get("n") and s.get("n_events"):
                bits += f" The {s['n']:,} questions also come from only {s['n_events']:,} separate events."
        else:
            bits = "We found too few comparable cases to lean on it."
        add(f"The starting point{where} is weak", bits + " A better comparison could move the forecast a lot.")
    steps = [s for p in parts for s in p["steps"] if s["on"]]
    if any(s["kind"] == "record" for s in steps):
        add("How far the past of one actor goes", "What the same actor did before is only a rough guide, and nobody has checked that our list of it is complete.")
    markets = [s for s in steps if s["kind"] == "market"]
    n_mkt = len(markets) + sum(p["start"]["kind"] == "market" for p in parts) + n_shared  # rivals' prices that were counted together with another one
    if not n_mkt:
        found = len((pack.get("market") or {}).get("related") or (pack.get("market") or {}).get("items") or [])
        add("No prediction market helped", (f"We looked at {found} market price{'s' if found != 1 else ''} and used none of them."
                                            if found else "We found no market price that bears on this question.")
            + " So this forecast does not know what people who bet real money think.")
    elif n_mkt <= 2:
        add("Few market prices to go on", f"Only {'one market price' if n_mkt == 1 else 'two market prices'} went into this forecast.")
    thin = []
    for s in markets:
        d = {**(mk.get(s["id"], {}).get("detail") or {})}
        oi, sp = d.get("open_interest"), d.get("spread")
        if (oi is not None and oi < 500) or (sp is not None and sp >= 0.08):
            thin.append(s["name"])
    if thin:
        some = f"“{thin[0]}”" if len(thin) == 1 else \
            ("both market prices we used" if len(thin) == 2 else "all the market prices we used") if len(thin) == len(markets) else \
            f"{len(thin)} of the {len(markets)} market prices we used"
        add("Thin market prices", f"Hardly anyone has money in the market{'s' if len(thin) > 1 else ''} behind {some}. "
            "A handful of traders can set a price like that.")
    news = [s for s in steps if s["kind"] == "news"]
    ages = [a for a in (_days_old(s["published_at"], as_of) for s in news) if a is not None]
    if not news:
        add("No news went into this forecast", "We used no news report. Something important may have happened that we do not mention.")
    elif ages:
        old = sum(a > 90 for a in ages)
        bits = []
        if min(ages) > 21:
            bits.append(f"The newest report we used was {_span(min(ages))} old when we made the forecast.")
        if 2 * old >= len(ages) and old:
            bits.append(f"{_count(old)} of the {len(ages)} reports {'was' if old == 1 else 'were'} more than three months old." if len(ages) > 1
                        else "It was more than three months old." if bits else "The only report we used was more than three months old.")
        if bits:
            add("The news is not fresh", " ".join(bits))
    weak = [s for s in news if s["weak_source"]]
    if weak:
        sites = sorted({_host(s["source_url"]).removeprefix("au.") for s in weak})
        add("Weak news sources", f"{_count(len(weak))} of the {len(news)} report{'s' if len(news) != 1 else ''} came from "
            f"{'a site' if len(sites) == 1 else 'sites'} that repackage{'s' if len(sites) == 1 else ''} other people’s stories ({', '.join(sites)}). "
            "Nothing in this record shows that we checked the original reporting.")
    return out


def _hidden_note(tgt: dict, odds: Optional[dict], checked: dict) -> str:
    """What is true about the hidden price: it was not handed over, but web searches and the other outcomes of the same event can give (some of) it away."""
    s = f"We did not give this price to the forecast until it was finished, but a web search {'of one of its runs showed' if odds['where'] == 'other' else 'showed it'} odds on the question (see the warning at the top)." if odds else \
        "We kept this price from the forecast until it was finished." if checked.get("unchecked") else \
        "The forecast never saw this price. We hid it until the forecast was finished."
    if tgt.get("siblings") == "all":
        return s + " It did see the prices of the other possible outcomes, which together say much the same."
    if tgt.get("siblings") == "some":
        return s + " It did see prices of other possible outcomes of the same event, which hint at it."
    return s + ("" if odds else " So it could not simply be copied.")


def _is_date(x) -> bool:
    return isinstance(x, str) and bool(re.fullmatch(r"\d{4}-\d\d-\d\d", x))


def _strike_words(x, own, question: str) -> str:
    """A bar of a ladder the way the question writes its own (``own``): 170.0 is "$170 billion" when the question says "$160 billion". Dates in words."""
    if _is_date(x):
        return day(x)
    x, own = _strike_value(x), _strike_value(own)
    pre = post = ""
    scale = 1.0
    for m in re.finditer(r"(\$?)(?<![\d.,])(\d[\d,]*(?:\.\d+)?)\s*(%|(?:trillion|billion|million|seats|points|degrees)\b)?", question):
        n, by = float(m.group(2).replace(",", "")), {"trillion": 1e12, "billion": 1e9, "million": 1e6}.get(m.group(3), 1.0)
        if n == own or n * by == own:
            pre, post, scale = m.group(1), m.group(3) or "", 1.0 if n == own else by
            break
    t = f"{x / scale:,.2f}".rstrip("0").rstrip(".")
    return pre + t + (post if post == "%" else " " + post if post else "")


def _bar_word(own, question: str) -> Optional[str]:
    """What the question asks of its own bar: "more than", "at least", "before". None if it does not say so right in front of the number."""
    if _is_date(own):
        return "before"
    for m in re.finditer(r"\b(more than|at least|at or above|above|over|greater than|less than|fewer than|at or below|below|under|at most|no more than|up to)\s+\$?(\d[\d,]*(?:\.\d+)?)\s*(trillion|billion|million)?", question, re.I):
        n = float(m.group(2).replace(",", ""))
        if _strike_value(own) in (n, n * {"trillion": 1e12, "billion": 1e9, "million": 1e6}.get(m.group(3), 1.0)):
            return m.group(1).lower()
    return None


def _rival_name(title: str, own: str) -> str:
    """"Will Angus Taylor become ..." next to "Will Anthony Albanese become ...": the words that differ. A "[name]" says it itself."""
    m = re.search(r"\[([^\]]+)\]\s*$", title)
    if m:
        return m.group(1)
    a, b = title.split(), own.split()
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    k = 0
    while k < min(len(a), len(b)) - i and a[-1 - k] == b[-1 - k]:
        k += 1
    return " ".join(a[i:len(a) - k])


def neighbours(question: dict, items: Sequence[dict], target: dict, on: set) -> dict:
    """What the pack knows about the questions next to ours: the other bars of the same ladder, and the prices of the other possible winners.

    Only for a drawing. The price of the question itself is the hidden one, so its own ticker is never passed on.
    """
    own, used = target.get("ticker") or "", False
    out = {"ladder": None, "rivals": [], "own": None}
    for it in items:
        d = it.get("detail") or {}
        if d.get("kind") == "ladder" and it.get("id") in on and _strike_value(d.get("target_strike")) is not None and d.get("relation") in ("ladder_above", "ladder_below"):
            t, rungs = d["target_strike"], []
            for r in d.get("rungs") or []:
                if r.get("ticker") == own or r.get("price") is None or _is_date(r.get("strike")) != _is_date(t) or _strike_value(r.get("strike")) in (None, _strike_value(t)):
                    continue
                fit = r.get("monotone_fit")
                p = float(r["price"] if fit is None else fit)
                if abs(p - float(r["price"])) <= .05:  # a price that its neighbours contradict by more is an empty order book, not an opinion
                    rungs.append({"at": _strike_value(r["strike"]), "text": _strike_words(r["strike"], t, question["text"]), "p": p, "evened": abs(p - float(r["price"])) >= .005})
            if rungs:
                out["ladder"] = {"step": it["id"], "relation": d["relation"], "at": _strike_value(t), "dates": _is_date(t), "word": _bar_word(t, question["text"]), "text": _strike_words(t, t, question["text"]), "rungs": sorted(rungs, key=lambda r: r["at"])}
        event = d.get("event_ticker")
        if event and own.startswith(event + "-") and d.get("ticker") != own and d.get("price") is not None and target.get("title"):
            name = _rival_name(str(d.get("title") or ""), str(target["title"]))
            if name:
                out["rivals"].append({"name": name, "p": float(d["price"])})
                used = used or it.get("id") in on
                out["own"] = _rival_name(str(target["title"]), str(d.get("title") or "")) or None
    if not used:  # prices that the forecast did not look at explain nothing
        out.update(rivals=[], own=None)
    out["rivals"].sort(key=lambda r: -r["p"])
    return out


def build_view(record: dict, result: Optional[dict] = None, pack: Optional[dict] = None, story: Optional[dict] = None,
               judgement: Optional[dict] = None, label: Optional[str] = None) -> dict:
    result, pack, story = result or {}, pack or {}, story or {}
    jd = _judged(judgement)
    jd.update({k: v for k, v in (record.get("story") or {}).items() if v})
    as_of, qn, br = record["as_of"], record["question"], record["base_rate"]
    mk = {x["id"]: x for x in (pack.get("market") or {}).get("items", []) if x.get("id")}
    dec = record.get("decomposition")
    kind = KINDS.get((dec or {}).get("formula"), "single") if dec and len(dec["sub_questions"]) > 1 \
        and any(s.get("start") for s in dec["sub_questions"]) else "single"  # an older breakdown only gave the start

    texts, order = {}, story.get("order") or []
    evs = sorted(record["evidence"], key=lambda e: order.index(e["id"]) if e["id"] in order else len(order))
    for e in evs:
        t = dict(jd["items"].get(e["id"], {}))
        t.update({k: e[k] for k in ("name", "learned", "why", "part", "note", "source_label") if e.get(k)})
        t.update((story.get("items") or {}).get(e["id"], {}))
        texts[e["id"]] = t
    is_mkt = {e["id"]: e.get("kind") == "market" or e["id"] in mk or e["claim"].startswith(("Related market (", "Ladder (")) for e in evs}
    names = {}
    for e in evs:
        names[e["id"]] = texts[e["id"]].get("name") or (_market_text(e, mk.get(e["id"]))[0] if is_mkt[e["id"]] else _short(plain(e["claim"])))

    def step(e):
        i, t, m = e["id"], texts[e["id"]], is_mkt[e["id"]]
        learned = t.get("learned") or (_market_text(e, mk.get(i))[1] if m else plain(e["claim"], names))
        lab, url = _source(e, mk.get(i) if m else None, as_of)
        note = t.get("note")
        return {"id": i, "name": names[i], "learned": learned, "why": t.get("why") or plain(e.get("reason"), names, prices=m),
                "log_lr": float(e["log_lr"]), "on": bool(e["enabled"]), "kind": "market" if m else "news", "source_label": lab if not t.get("source_label") or (not m and t["source_label"] in _host(e.get("source_url") or "")) else t["source_label"],
                "source_url": url, "published_at": e.get("published_at"), "note": note, "weak_source": not m and is_aggregator(url)}

    if kind == "single":
        start = _category_start(br, pack)
        ov = br.get("start") or (dec["sub_questions"][0].get("start") if dec and len(dec["sub_questions"]) == 1 else None)
        if ov:
            start = {**start, **{k: v for k, v in _start(ov, br["p0"], as_of).items() if v is not None}}
        elif dec and (record.get("updates") or {}).get("prior_source") == "decomposition":
            start = _start({"p": dec["combined_p"], "lo": start["own_lo"], "hi": start["own_hi"], "weak": True, "kind": "judgement",
                            "sentence": "We started from our own estimate of the steps this question needs."}, br["p0"], as_of)
        parts = [{"id": dec["sub_questions"][0]["id"] if ov and dec else "A", "name": story.get("name") or "The whole question", "question": qn["text"], "given": None, "start": start,
                  "steps": [step(e) for e in evs]}]
    else:
        parts, prev = [], None
        extra = {x.get("id"): x for x in ((pack.get("breakdown") or {}).get("parts") or [])}
        for s in dec["sub_questions"]:
            x = {**extra.get(s["id"], {}), **{k: v for k, v in s.items() if v is not None}}
            nm = x.get("name") or _short(x.get("text"))
            given = x.get("given") if kind == "chain" else None
            parts.append({"id": s["id"], "name": nm, "question": x.get("text"), "given": given or (prev if kind == "chain" else None),
                          "start": _start(x.get("start") or {}, s["p"], as_of),
                          "steps": [step(e) for e in evs if (texts[e["id"]].get("part") or e.get("part")) == s["id"]]})
            prev = nm
        placed = {s["id"] for p in parts for s in p["steps"]}
        lost = [names[e["id"]] for e in evs if e["enabled"] and e["id"] not in placed]
    for p, raw in zip(parts, [s.get("start") or {} for s in (dec or {}).get("sub_questions") or []]):
        if raw.get("without"):
            p["start"] = _start(raw["without"], raw["without"]["p"], as_of)
            p["steps"].insert(0, own_step(p, raw, as_of))
    for p in parts:
        p["refused"] = [r for r in pack.get("refused_counts") or [] if r["part"] == p["id"] or len(parts) == 1]
        st = (story.get("start") or {}).get(p["id"]) or (story.get("start") or {}).get("") or {}
        p["start"].update({k: st[k] for k in ("sentence", "source_label") if st.get(k)})
        _widen(p["start"])

    left_out = [s for p in parts for s in p["steps"] if not s["on"]]
    if kind != "single":
        left_out += [step(e) for e in evs if not e["enabled"] and e["id"] not in placed]
    for p in parts:
        p["steps"] = [s for s in p["steps"] if s["on"]]

    raw = [(logit(p["start"]["p"]), [s["log_lr"] for s in p["steps"]]) for p in parts]
    q = whole_q(kind, raw)
    run, wo = running(kind, raw), without(kind, raw)
    n = 0
    for p, (a, xs) in zip(parts, raw):
        p["p"] = part_p(a, xs)
        for k, s in enumerate(p["steps"]):
            s["whole"], s["without"] = [run[n], run[n + 1]], wo[n]
            s["link"] = [part_p(a, xs[:k]), part_p(a, xs[:k + 1])]
            n += 1
    q_rec = float(record["q"])
    alerts = [f"“{x}” belongs to no link of this question, so it is not in the sums below." for x in (lost if kind != "single" else [])]
    if result.get("valid") is False:
        alerts.append("This forecast failed our own checks. Do not rely on it.")
    if (result.get("meta") or {}).get("choice_unread"):
        alerts.append("Our program could not read which markets and past cases the AI model chose, so this forecast was made without them.")
    if abs(q - q_rec) > 1e-6:
        alerts.append(f"The steps on this page add up to {pct_text(q)}, but the saved forecast says {pct_text(q_rec)}. "
                      "Treat this page with care.")

    pre = {**jd, **{k: v for k, v in story.items() if v not in (None, [], {})}}
    on_mkt = {e["id"] for e in record["evidence"] if e["enabled"] and is_mkt[e["id"]]}
    shared = sum(1 for x in (judgement or {}).get("items") or [] if isinstance(x, dict) and is_mkt.get(x.get("id")) and x["id"] not in on_mkt and x.get("same_fact_as") in on_mkt)
    unknowns = code_unknowns(parts, pack, as_of, mk, shared)
    odds, checked = result.get("price_seen"), (result.get("harness") or {}).get("answer_hidden") or {}
    if told(odds):
        alerts.insert(0, told(odds))
        unknowns.insert(0, {"title": f"How much the {'betting odds' if odds['kind'] == 'betting' else 'published chance'} moved it", "from": "code",
                            "text": "A web search showed the AI model the very kind of number that it was meant to do without. We cannot tell whether the answer would have been different."})
    elif checked.get("unchecked"):
        unknowns.append({"title": "Whether it saw betting odds", "from": "code",
                         "text": "This forecast was made in an interactive session. What its web searches showed was not logged, so nobody checked them for betting odds."})
    for u in pre.get("unknowns") or []:
        unknowns.append({"title": u.get("title"), "text": u["text"], "from": "model"} if isinstance(u, dict) else
                        {"title": None, "text": str(u), "from": "model"})

    tgt = result.get("target") or (pack.get("_target") if result.get("valid") is not False else None) or {}
    says = None
    if tgt.get("price") is not None:
        seen = bool(pack.get("use_target_price"))
        says = {"p": float(tgt["price"]), "title": tgt.get("title") or qn["text"],
                "url": _source({"source_url": tgt.get("url") or ""}, {"detail": {"ticker": tgt.get("ticker") or ""}}, as_of)[1] or None,
                "note": "This price was used in the forecast, because the person who asked allowed it." if seen else
                _hidden_note(tgt, odds, checked) + (" " + (pack.get("_target") or {})["caveat"] if (pack.get("_target") or {}).get("caveat") else ""), "seen": seen}
    elif story.get("same_question_market") in mk:
        m = mk[story["same_question_market"]]["detail"]
        says = {"p": float(m["price"]), "title": m.get("title") or "", "url": _source({"source_url": ""}, {"detail": m}, as_of)[1], "seen": True,
                "note": story.get("same_question_note") or "This run was shown this price before it answered, so the two numbers are not independent."}

    rng = sensitivity(kind, raw, [p["start"]["lo"] for p in parts], [p["start"]["hi"] for p in parts])
    votes = [float(x["q"]) for x in (result.get("meta") or {}).get("votes") or [] if x.get("valid")]
    if len(votes) > 1:  # the model's own unsteadiness is one of the things the answer depends on
        rng = {**rng, "lo": min(rng["lo"], *votes), "hi": max(rng["hi"], *votes),
               "vote_starts": [x["start"] for x in result["meta"]["votes"] if x.get("valid") and x.get("start")]}
    asked = (result.get("meta") or {}).get("votes_asked") or len((result.get("meta") or {}).get("votes") or [])
    rng = {**rng, "votes": votes, "asked": asked}
    log = record.get("log") or {}
    return {"version": VIEW_VERSION,
            "label": story.get("label") or label, "notice": story.get("notice"), "fact": story.get("fact"), "alerts": alerts, "valid": result.get("valid"),
            "question": {"text": qn["text"], "yes_if": qn["resolution_criteria"], "deadline": qn["deadline"], "edge_cases": list(qn.get("edge_cases") or [])},
            "as_of": as_of, "made_at": log.get("finished_at") or as_of, "model": log.get("model"),
            "structure": {"kind": kind, "note": story.get("structure_note") or (dec or {}).get("note")}, "parts": parts, "q": q, "range": rng,
            "answer": {"pct": int(math.floor(100 * q + 0.5)), "odds": odds_words(q), "words": answer_words(q), "because": pre.get("because")},
            "would_change": [{k: w.get(k) for k in ("event", "when", "direction", "why")} for w in pre.get("would_change") or []],
            "unknowns": unknowns,
            "not_used": [{"name": s["name"], "text": s["learned"], "why": "T" + NOT_COUNTED.split(s["note"])[1][1:] if NOT_COUNTED.search(s.get("note") or "") else
                          "" if re.match(r"Code default", s["why"]) else s["why"],
                          "source_url": s["source_url"], "auto": bool(re.match(r"n\d", str(s["id"])))} for s in left_out],
            "neighbours": neighbours(qn, (pack.get("market") or {}).get("items", []), result.get("target") or pack.get("_target") or {}, {s["id"] for p in parts for s in p["steps"]}),
            "market_says": says, "expert": _expert(record, result, pack, parts, left_out, mk, story.get("items") or {})}


def _expert(record: dict, result: dict, pack: dict, parts: list, left_out: list, mk: dict, over: dict) -> dict:
    """Everything the v0.3 page showed, unedited."""
    l1, br = result.get("l1") or {}, record["base_rate"]
    part_of = {s["id"]: p["id"] for p in parts for s in p["steps"]}
    order = [s["id"] for p in parts for s in p["steps"]] + [s["id"] for s in left_out]
    ev = {e["id"]: e for e in record["evidence"]}
    items = []
    for i in order:
        if i not in ev:  # the subject's own record: part of the saved start, a step on the page
            s = next(s for p in parts for s in p["steps"] if s["id"] == i)
            items.append({"id": i, "part": part_of[i], "on": True, "kind": "own record", "claim": s["learned"], "reason": "half of the start (code)", "url": s["source_url"],
                          **{k: s.get(k) for k in ("log_lr", "published_at", "note")}, **dict.fromkeys(("implied_p", "weight", "default_log_lr", "log_lr_model"))})
            continue
        e, m = ev[i], mk.get(i) or {}
        items.append({"id": i, "part": part_of.get(i) or e.get("part") or parts[0]["id"], "on": bool(e["enabled"]), "log_lr": float(e["log_lr"]),
                      "kind": m.get("kind") or ("web" if i.startswith("w") else "news" if i.startswith("n") else "market"),
                      "claim": over.get(e["id"], {}).get("claim") or e["claim"], "reason": over.get(e["id"], {}).get("why") or e.get("reason") or "", "url": e["source_url"], "published_at": e.get("published_at"),
                      "implied_p": m.get("implied_p"), "weight": m.get("weight"), "default_log_lr": m.get("default_log_lr"),
                      "log_lr_model": e.get("log_lr_model"), "note": e.get("note")})
    ck = [{"name": k, "ok": bool(v.get("ok")), "detail": str(v.get("detail") or "")} for k, v in (l1.get("checks") or {}).items()]
    ck += [{"name": "harness:" + k, "ok": bool(v.get("ok")), "detail": str(v.get("detail") or "")} for k, v in (result.get("harness") or {}).items()]
    warn = [{"name": w[0], "detail": w[1] if len(w) > 1 else ""} if isinstance(w, (list, tuple)) else {"name": str(w), "detail": ""}
            for w in l1.get("warnings") or []]
    log, meta = record.get("log") or {}, result.get("meta") or {}
    nw = pack.get("news") or {}  # a computer without a news index (pack.NO_NEWS): the page has to say that no news was read
    no_index = {"no_index": True} if nw.get("source") == "gkg" and "index" in nw and nw["index"] is None else {}
    if nw.get("source") == "gkg" and nw.get("calls") and all(c.get("error") for c in nw["calls"]):
        no_index["failed"] = True
    return {"record_id": record["record_id"], "mode": record.get("mode"), "model": log.get("model"), "method_version": log.get("method_version"),
            "ticker": record["question"].get("market_ticker"), "q": record["q"], "p0": br["p0"], "n": br.get("n"),
            "reference_class": br.get("reference_class"), "source": br.get("source"), "computation": br.get("computation"),
            "items": items, "checks": ck, "warnings": warn, "flags": list(result.get("flags") or []), "bounds": list(result.get("bounds") or []),
            "notes": record.get("notes"), "wall_s": meta.get("wall_s"), "snapshot": pack.get("snapshot"),
            "news": {k: (pack.get("news") or {}).get(k) for k in ("source", "covered_until")} | no_index, "as_of": record["as_of"]}
