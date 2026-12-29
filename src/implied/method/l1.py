"""L1: deterministic checks on forecast records, no outcome needed (DESIGN_method_v0.md).

    python -m implied.method check <records.jsonl> [--tasks <bank dir or tasks.jsonl>] [--runs <batch dir>] [--out report.json]

A CHECK that is not ok fails the record. A WARNING (``warnings`` in the report) never does: it marks what a reader
should look at, but what an honest agent can also do for a harmless reason.

Per-record checks (stable names; a check that does not apply to a record is OMITTED from that
record's report, and summary pass rates are over the records where the check ran):

* ``schema``               parses as a ForecastRecord (schema.py). If it fails, nothing else runs.
* ``arithmetic``           updates.prior, logit_prior, sum_log_lr, logit_q_raw and q_raw are
                           reproduced by arithmetic.recompute() to ARITH_TOL = 1e-6.
* ``decomposition``        (only with a decomposition) combined_p reproduces the formula over the
                           sub-question p's to 1e-6; sum_exclusive <= 1; custom expressions are
                           safe, use at least one sub-question and land in [0, 1].
* ``parts``                (only method-v0.6 with prior_source "parts") every part's p is its start moved by its own enabled items; a
                           start's number is the one its count or its logged base-rate answer gives; a start with a page
                           cites a page of the retrieval log, dated before as_of; and q is not above any link of a chain.
* ``calibration``          calibration.q = identity(q_raw) or H1(q_raw; a, b, w, base_rate) to
                           1e-6, and the top-level q equals calibration.q.
* ``source_dates``         every evidence item (enabled or not) has published_at <= as_of, and
                           base_rate.source_published_at <= as_of; it is required when
                           base_rate.source holds a URL ("task anchor" and dataset names need none).
                           A date-only value counts as the end of that UTC day (schema.parse_when).
* ``sources_retrieved``    (when the log is COMPLETE, i.e. a runner wrote it: provenance.log_complete;
                           otherwise only when log.retrieval_log is not empty) the URL of every enabled
                           evidence item and of the base rate is in the retrieval log (opened, or
                           listed by a search). Compared after normalise_url(): no scheme, www,
                           fragment, trailing slash or tracking parameters; an archive link equals
                           the page it archives. D-87.5 (method-v0.3): with a complete log every
                           cited page must be in it; an EMPTY complete log means nothing was
                           retrieved, so every cited URL fails (M3-S1). In a hand-made log a page
                           missing whose SITE is in it is only a warning; a site never seen fails.
* ``base_rate_provenance`` (only with a complete log; D-87.5) the base rate came from a tool output:
                           its URL is in the retrieval log or a producing tool ran (page, search,
                           code, base-rate command), and, when the run's tool outputs
                           are given (the runner always gives them; ``check --runs``), n occurs in
                           one of them. ONLY stale_anchor's "task anchor" prior (source "task anchor" and
                           p0 = log.anchor_price) needs none; n <= 1 no longer passes elsewhere (D-88.4,
                           FX2-S2, method-v0.4).
* ``base_rate_tool``       (only with a complete log) a logged base-rate answer matches the runner-filled block's
                           n, k, p0 and query hash. The record's n equals the tool's n and its p0 is within 0.005
                           of the tool's p0 (D-89). Log adjustments as evidence. stale_anchor uses the task anchor.
* ``research_step``        (only stale_anchor with a complete log; D-88.3) at least one search (WebSearch, news search)
                           ran before the record was written.
* ``base_rate``            n >= 1, a non-empty source, a non-empty computation, 0 < p0 < 1.
* ``large_update_sources`` if |sum of enabled log_lr| > LARGE_UPDATE (1.0): without the registrable
                           domain that pushes most in that direction, the other domains still
                           push >= MIN_SECOND_PUSH (0.2) the same way. source_domain() reads the
                           page behind an archive link; an archive link that names no page is
                           nobody's second source.
* ``evidence_direction``   (only with evidence) "up" <=> log_lr > 0, "down" <=> log_lr < 0,
                           "neutral" <=> log_lr == 0, for every item.
* ``mode_consistency``     hidden_price: no market_price_seen and no anchor_price; stale_anchor:
                           no market_price_seen, anchor_price and anchor_as_of given, anchor_as_of
                           < as_of, and updates.prior = anchor_price unless ``notes`` gives the
                           reason (the word "prior" or "anchor" in it; then a warning); no_market: no market_price_seen and no market_ticker.
* ``coherence_declared``   (only with coherence entries) no entry has ok = false, and
                           values["self"], when given, equals q to 1e-6.
* ``change_log``           (only with entries) as_of increases and ends at or before the record's;
                           each q_before = the previous q_after; the last q_after = q; added and
                           changed evidence ids exist (or were removed later), removed ids are gone
                           or disabled (or were added again later).
* ``task_match``           (only with ``--tasks``) the record's Task exists and mode, as_of, the
                           question block, market_price_seen, anchor_price and anchor_as_of are
                           the Task's. Other edge_cases, and a visible price the record does not
                           report, are warnings.

Warnings: ``method_version`` (not this checker's), ``duplicate_record_id``, ``source_not_in_log``, ``snippet_only``
(D-88.4: an enabled item cites a page the run saw only as a search-result snippet; listed counts as retrieved, but the claim
may say only what the snippet says; each record's report lists the ids, the summary gives ``snippet_only.rate``),
``decomposition_shift`` (a decomposition prior more than 1 log-odds unit from p0: the move has no
dated evidence behind it), ``offsetting_updates`` (one direction sums to > 1 from a single domain, but
the net is small), ``stale_evidence`` (stale_anchor: an enabled item published before the anchor, so
already in its price), ``prior_not_anchor``, ``task_match``, ``family_not_compared`` (a declared family
relation without a counterpart in the batch).

Family checks (across the batch; only for records whose question has a family_id and a
family_relation). Records are grouped by (family_id, log.runner_id, UTC date of as_of); within
a group only the LATEST record per question_id (by as_of, then file order) takes part, earlier
duplicates get no family checks. A family check appears on a record only if at least one
comparison was made; every record involved in a comparison gets the result.

* ``coh_conjunction``      implies kind "conjunction":     q(A and B) <= q(A) + COHERENCE_TOL
* ``coh_primary_general``  implies kind "primary_general": q(general) <= q(primary) + tol
* ``coh_subset``           implies kind "subset":          q(X) <= q(Y) + tol when X implies Y
* ``coh_ladder``           rungs of one ladder_id are monotone in order_key as declared
                           (pairwise; mixed declarations fail)
* ``coh_exclusive``        one group sums to <= 1 + tol; exactly 1 within EXHAUSTIVE_SUM_TOL
                           (0.02) if exhaustive and all n_outcomes members are present (an
                           incomplete or size-unknown exhaustive group is checked for <= 1 only)

The q used by family checks is the final (calibrated) q.

Report JSON: {"summary": {...}, "records": [{"record_id", "line", "question_id",
"method_version", "pass", "checks": {name: {"ok": bool, "detail": str}}, "warnings": [{"check": str,
"detail": str}]}, ...]}. A record passes iff every check in its report is ok. A check that raises is a
failed check of that record only.

Exit codes of the command: 0 = every record passes, 1 = at least one record fails,
2 = usage error (missing file, no records, bad arguments).
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence, Union
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit

from pydantic import ValidationError

from .arithmetic import ARITH_TOL, MethodArithmeticError, calibrate, clip, combine, logit, recompute, share_rate
from .provenance import (P0_TOL, base_rate_outputs, log_complete, n_in_texts, p0_consistent, producing_calls,
                         tool_outputs_for_run)
from .schema import ForecastRecord, PartsRecord, iter_jsonl, parse_utc, parse_when, record_from_dict
from .version import METHOD_VERSION, METHOD_VERSION_PARTS

LARGE_UPDATE = 1.0
MIN_SECOND_PUSH = 0.2     # log-odds the other domains must add to a large update without its biggest domain
DECOMPOSITION_SHIFT = 1.0
COHERENCE_TOL = 1e-6
EXHAUSTIVE_SUM_TOL = 0.02

RECORD_CHECKS = ("schema", "arithmetic", "decomposition", "parts", "calibration", "source_dates", "base_rate",
                 "sources_retrieved", "base_rate_provenance", "base_rate_tool", "research_step", "large_update_sources", "evidence_direction", "mode_consistency",
                 "coherence_declared", "change_log", "task_match")
FAMILY_CHECKS = ("coh_conjunction", "coh_primary_general", "coh_subset", "coh_ladder",
                 "coh_exclusive")
ALL_CHECKS = RECORD_CHECKS + FAMILY_CHECKS + ('paired_news_snapshot',)
_IMPLIES_CHECK = {"conjunction": "coh_conjunction", "primary_general": "coh_primary_general",
                  "subset": "coh_subset"}

# Second-level labels under a two-letter country TLD that act as public suffixes (co.uk, com.au,
# gov.au, ac.jp, ...), and hosting suffixes whose subdomains belong to different publishers.
_CC_SECOND_LEVEL = {"co", "com", "org", "net", "gov", "ac", "edu", "gob", "or", "ne", "go", "mil",
                    "nic", "ltd", "plc", "sch", "nhs", "asn", "id", "info", "biz"}
_PRIVATE_SUFFIXES = ("github.io", "blogspot.com", "wordpress.com", "substack.com")


def _ok(detail: str = "") -> dict:
    return {"ok": True, "detail": detail}


def _fail(detail: str) -> dict:
    return {"ok": False, "detail": detail}


def _fmt(x: float) -> str:
    return f"{x:.7g}"


# --------------------------------------------------------------------------- domains

def registrable_domain(url_or_host: str) -> str:
    """Approximate registrable domain (eTLD+1) without the public-suffix list: lower-case host,
    no port, no trailing dot; "a.b.example.co.uk" -> "example.co.uk"; "news.example.com" ->
    "example.com"; "x.substack.com" -> "x.substack.com"; IP addresses are returned whole."""
    s = (url_or_host or "").strip()
    host = urlsplit(s).hostname if "://" in s else s.split("/")[0].split(":")[0]
    host = (host or "").lower().rstrip(".")
    if not host:
        return ""
    try:
        ipaddress.ip_address(host)
        return host
    except ValueError:
        pass
    labels = host.split(".")
    for suf in _PRIVATE_SUFFIXES:
        if host.endswith("." + suf):
            return ".".join(labels[-(suf.count(".") + 2):])
    if len(labels) >= 3 and len(labels[-1]) == 2 and labels[-2] in _CC_SECOND_LEVEL:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:])


_ARCHIVE_HOSTS = {"web.archive.org", "archive.ph", "archive.today", "archive.is", "archive.li",
                  "archive.vn", "archive.fo", "archive.md", "webcache.googleusercontent.com"}
_INNER = re.compile(r"(?:^|[/:=])(https?:/{1,2}\S+)$", re.I)
_INNER_BARE = re.compile(r"(?:/web/\d{4,14}[a-z_]*/|/\d{4,14}/|cache:(?:[\w-]+:)?)((?:[\w-]+\.)+[a-z]{2,}(?:/\S*)?)$", re.I)
_SAME_PUBLISHER = {"bbc.com": "bbc.co.uk", "guardian.co.uk": "theguardian.com"}
_TRACKING = re.compile(r"^(?:utm_\w+|fbclid|gclid|dclid|msclkid|mc_[ce]id|igshid|cmpid|cmp|ref|ref_src|ref_url|smid|"
                       r"partner|campaign_id|ocid|ito|sref|taid|guccounter|amp|outputtype|at_medium|at_campaign)$", re.I)
_URL = re.compile(r"https?://[^\s<>\"')\]]+", re.I)


def _host(url: str) -> str:
    return (urlsplit(url if "://" in url else f"//{url}").hostname or "").lower().rstrip(".")


def archived_url(url: str) -> Optional[str]:
    """The page behind an archive or cache link; "" when the link does not name it; None for an ordinary URL."""
    if _host(url) not in _ARCHIVE_HOSTS:
        return None
    rest = unquote(url.split("://", 1)[-1])
    rest = rest[rest.find("/"):] if "/" in rest else ""
    rest = re.split(r"[&+ ]", rest)[0] if "cache:" in rest else rest
    m = _INNER.search(rest[max(rest.lower().rfind("http:/"), rest.lower().rfind("https:/"), 1) - 1:]) or \
        _INNER_BARE.search(rest)
    return re.sub(r"^(https?):/{1,2}", r"\1://", m.group(1)) if m else ""


def source_domain(url: str) -> str:
    """Who published a source: registrable_domain() of the page itself (of the archived page for an archive link);
    "" for an archive link that does not name its page. A few publishers with two domains count once (bbc.com)."""
    inner = archived_url(url)
    if inner == "":
        return ""
    d = registrable_domain(inner or url)
    return _SAME_PUBLISHER.get(d, d)


def normalise_url(url: str) -> str:
    """One key per page: the archived page for an archive link; no scheme, www./m./amp. prefix, default port,
    fragment, trailing slash or tracking parameters; parameters sorted."""
    u = urlsplit((archived_url(url) or url).strip())
    host = re.sub(r"^(?:www\d?|m|amp|mobile)\.", "", (u.hostname or "").lower().rstrip("."))
    port = f":{u.port}" if u.port and u.port not in (80, 443) else ""
    query = urlencode(sorted((k, v) for k, v in parse_qsl(u.query, keep_blank_values=True) if not _TRACKING.match(k)))
    path = re.sub(r"/(?:amp|index\.html?)/?$", "", re.sub(r"/{2,}", "/", unquote(u.path))).rstrip("/")
    return f"{host}{port}{path}" + (f"?{query}" if query else "")


# --------------------------------------------------------------------------- per-record checks

def _check_arithmetic(rec: ForecastRecord) -> dict:
    try:
        r = recompute(rec)
    except MethodArithmeticError as e:
        return _fail(f"cannot recompute: {e}")
    u = rec.updates
    bad = []
    for name in ("prior", "logit_prior", "sum_log_lr", "logit_q_raw", "q_raw"):
        got, want = float(getattr(u, name)), float(r[name])
        if not abs(got - want) <= ARITH_TOL:
            bad.append(f"{name}: recorded {_fmt(got)} vs recomputed {_fmt(want)}")
    if bad:
        return _fail("; ".join(bad))
    return _ok(f"q_raw {_fmt(r['q_raw'])} reproduced ({r['n_enabled']} enabled evidence items, "
               f"prior from {r['prior_source']})")


def _check_decomposition(rec: ForecastRecord) -> Optional[dict]:
    d = rec.decomposition
    if d is None:
        return None
    try:
        want = combine(d.formula, {s.id: s.p for s in d.sub_questions}, d.expression)
    except MethodArithmeticError as e:
        return _fail(f"{d.formula}: {e}")
    if not abs(d.combined_p - want) <= ARITH_TOL:
        return _fail(f"{d.formula}: combined_p recorded {_fmt(d.combined_p)} vs recomputed {_fmt(want)}")
    if d.formula == "custom_expression" and not set(re.findall(r"[A-Za-z_]\w*", d.expression)) & \
            {s.id for s in d.sub_questions}:
        return _fail("custom_expression uses none of the sub-questions: the number is not derived from them")
    return _ok(f"{d.formula} over {len(d.sub_questions)} sub-questions = {_fmt(want)}")


def _halfway(st) -> bool:
    """A start without one count of its own (harness ``counts.pool`` and ``counts.one_sided``): halfway in log-odds between two counts, or between one count and
    the broad rate that the start's sentence names in whole percent. Every count behind it must itself be (k + 1) / (n + 2)."""
    cs = st.counts
    if any(not c.n or not 0 <= c.k <= c.n or not abs(c.p - (c.k + 1) / (c.n + 2)) <= ARITH_TOL for c in cs) or not 0.0 < st.p < 1.0:
        return False
    if st.without:  # the subject's own record (harness ``counts.with_own``): halfway between it and the start that stands without it
        return len(cs) <= 2 and abs(logit(st.p) - (sum(logit(c.p) for c in cs) / len(cs) + logit(st.without.p)) / 2) <= 1e-6
    if len(cs) == 2:
        return abs(logit(st.p) - (logit(cs[0].p) + logit(cs[1].p)) / 2) <= 1e-6
    named = re.search(r"(?:our first, rougher start|the broad rate for this topic) \((\d{1,3})%\)", st.sentence)
    if len(cs) != 1 or not named:
        return False
    broad = 1 / (1 + math.exp(logit(cs[0].p) - 2 * logit(st.p)))
    return abs(100 * broad - int(named.group(1))) <= 0.5 + 1e-6


def _check_parts(rec: ForecastRecord, outputs: Optional[list] = None) -> Optional[dict]:
    """method-v0.6 with prior_source "parts". The arithmetic of every part, and where its start came from."""
    if not isinstance(rec, PartsRecord):
        return None
    d, as_of, bad = rec.decomposition, parse_utc(rec.as_of), []
    try:
        want = recompute(rec)["parts"]
    except MethodArithmeticError as e:
        return _fail(f"cannot recompute the parts: {e}")
    pages, _, _ = _retrieved(rec)
    answers = None if outputs is None else base_rate_outputs(outputs, rec.as_of, rec.question.event_ticker)
    for i, s in enumerate(d.sub_questions):
        st = s.start
        if not abs(s.p - want[s.id]["p"]) <= ARITH_TOL:
            bad.append(f"{s.id}: p recorded {_fmt(s.p)} vs recomputed {_fmt(want[s.id]['p'])}")
        if d.formula == "product" and rec.q > s.p + ARITH_TOL:
            bad.append(f"q {_fmt(rec.q)} is above the necessary step {s.id} ({_fmt(s.p)})")
        if d.formula == "product" and (i > 0) != bool((s.given or "").strip()):
            bad.append(f"{s.id}: a chain's first link has no condition and every later link has one")
        if d.formula == "sum_exclusive" and (s.given or "").strip():
            bad.append(f"{s.id}: a route has no condition")
        if st.without and st.without.without:
            bad.append(f"{s.id}: the subject's own record can only count once")
        if st.without and (not st.weak or not st.counts or sum(c.yes for c in st.cases or []) != st.counts[0].k):
            bad.append(f"{s.id}: a start with the subject's own record is weak, and its list of periods gives the count")
        for st in filter(None, (st, st.without)):  # the start beside the subject's own record has to hold by itself too
            if not (st.lo - ARITH_TOL <= st.p <= st.hi + ARITH_TOL) or not 0.0 < st.p < 1.0:
                bad.append(f"{s.id}: start {_fmt(st.p)} is not inside its own range [{_fmt(st.lo)}, {_fmt(st.hi)}]")
            if st.kind == "same_kind" and (not st.n_events or st.event_votes is None
                                           or not abs(st.p - (st.event_votes + 1) / (st.n_events + 2)) <= ARITH_TOL):
                bad.append(f"{s.id}: the start is not the count's ({st.event_votes} votes of {st.n_events} events)")
            if st.kind == "history" and st.n is None and st.k is None and st.counts:
                if not _halfway(st):
                    bad.append(f"{s.id}: the start is not halfway between its counts, or between its one count and the broad rate it names")
            elif st.kind == "history" and (not st.n or st.k is None or not 0 <= st.k <= st.n
                                         or not abs(st.p - (st.k + 1) / (st.n + 2)) <= ARITH_TOL):
                bad.append(f"{s.id}: the start is not the count's ({st.k} of {st.n})")
            if st.kind in ("history", "market") and not st.source_url:
                bad.append(f"{s.id}: a {st.kind} start needs its page")
            if st.source_url and normalise_url(st.source_url) not in pages:
                bad.append(f"{s.id}: the start's page {st.source_url} was never opened or listed in this run")
            if st.published_at and parse_when(st.published_at) > as_of:
                bad.append(f"{s.id}: the start's page is dated {st.published_at}, after as_of {rec.as_of}")
            if st.kind == "category" and answers is not None and not any(
                    o["query_hash"] == st.query_hash and abs(share_rate(d.formula, o.get("p0_event_weighted", o["p0"]), st.shared_by) - st.p) <= ARITH_TOL
                    for o in answers):
                bad.append(f"{s.id}: no logged base-rate answer gives the start {_fmt(st.p)}")
            if st.shared_by != (len(d.sub_questions) if st.kind == "category" and len(d.sub_questions) > 1 else None):
                bad.append(f"{s.id}: a rate of whole questions is shared by all parts, and nothing else is")
    return _fail("; ".join(bad)) if bad else _ok(f"{len(d.sub_questions)} part(s) reproduced")


def _check_calibration(rec: ForecastRecord) -> dict:
    c = rec.calibration
    try:
        want = calibrate(rec.updates.q_raw, c.method, c.params)
    except MethodArithmeticError as e:
        return _fail(f"{c.method}: {e}")
    bad = []
    if not abs(c.q - want) <= ARITH_TOL:
        bad.append(f"calibration.q recorded {_fmt(c.q)} vs {c.method}(q_raw) = {_fmt(want)}")
    if not abs(rec.q - c.q) <= ARITH_TOL:
        bad.append(f"q {_fmt(rec.q)} != calibration.q {_fmt(c.q)}")
    return _fail("; ".join(bad)) if bad else _ok(f"{c.method}: q = {_fmt(rec.q)}")


def _check_source_dates(rec: ForecastRecord) -> dict:
    as_of = parse_utc(rec.as_of)
    bad = []
    for e in rec.evidence:
        if not e.published_at:
            bad.append(f"{e.id}: no published_at")
        elif parse_when(e.published_at) > as_of:
            bad.append(f"{e.id}: published_at {e.published_at} is after as_of {rec.as_of}")
    sp = rec.base_rate.source_published_at
    if not sp and _URL.search(rec.base_rate.source or ""):
        bad.append("base_rate: the source is a URL without source_published_at")
    if sp and parse_when(sp) > as_of:
        bad.append(f"base_rate: source_published_at {sp} is after as_of {rec.as_of}")
    if bad:
        return _fail("; ".join(bad))
    return _ok(f"{len(rec.evidence)} evidence dates <= as_of")


def _check_base_rate(rec: ForecastRecord) -> dict:
    b = rec.base_rate
    bad = []
    if b.n is None or b.n < 1:
        bad.append(f"n missing or < 1 (n = {b.n})")
    if not (b.source or "").strip():
        bad.append("no source")
    if not (b.computation or "").strip():
        bad.append("no computation")
    if not (0.0 < b.p0 < 1.0):
        bad.append(f"p0 = {b.p0} must be strictly between 0 and 1")
    return _fail("; ".join(bad)) if bad else _ok(f"p0 {_fmt(b.p0)}, n {b.n}")


def _check_large_update(rec: ForecastRecord) -> dict:
    enabled = [e for e in rec.evidence if e.enabled]
    if isinstance(rec, PartsRecord) and len(rec.decomposition.sub_questions) > 1:  # the rule holds inside each part
        res = {s.id: _large_update([e for e in enabled if e.part == s.id]) for s in rec.decomposition.sub_questions}
        return {"ok": all(r["ok"] for r in res.values()), "detail": "; ".join(f"{k}: {r['detail']}" for k, r in res.items())}
    return _large_update(enabled)


def _large_update(enabled: Sequence) -> dict:
    s = 0.0
    for e in enabled:
        s += e.log_lr
    if not abs(s) > LARGE_UPDATE:
        return _ok(f"not a large update (|sum log_lr| = {_fmt(abs(s))} <= {LARGE_UPDATE:g})")
    push = _pushes(enabled, 1.0 if s > 0 else -1.0)
    unnamed = push.pop("", 0.0)
    top = max(push, key=lambda d: (push[d], d)) if push else None
    rest = sum(v for d, v in push.items() if d != top)
    seen = ", ".join(f"{d} {_fmt(v)}" for d, v in sorted(push.items())) or "none"
    if unnamed:
        seen += f"; archive links that name no page {_fmt(unnamed)} (not counted)"
    if rest >= MIN_SECOND_PUSH - ARITH_TOL:
        return _ok(f"|sum log_lr| = {_fmt(abs(s))} > 1 backed by {len(push)} domains ({seen})")
    return _fail(f"|sum log_lr| = {_fmt(abs(s))} > 1 but the items in that direction come from {len(push)} registrable "
                 f"domain(s) ({seen}); without the largest the others push {_fmt(rest)}, need >= {MIN_SECOND_PUSH:g}")


def _pushes(enabled: Sequence, sign: float) -> dict:
    """{source domain: summed |log_lr|} of the items that push in the direction of ``sign``."""
    out: dict = {}
    for e in enabled:
        if e.log_lr * sign > 0:
            d = source_domain(e.source_url)
            out[d] = out.get(d, 0.0) + abs(e.log_lr)
    return out


def _retrieved(rec: ForecastRecord) -> tuple[set, set, set]:
    """(pages seen, sites seen, pages whose only fetch failed), normalised."""
    pages, sites, failed = set(), set(), set()
    for r in rec.log.retrieval_log:
        key = normalise_url(r.url)
        if (r.model_extra or {}).get("status") in ("error", "no_result"):
            failed.add(key)
        else:
            pages.add(key)
        sites.add(source_domain(r.url))
    return pages, sites, failed - pages


def _check_retrieved(rec: ForecastRecord, warn: list) -> Optional[dict]:
    complete = log_complete(rec)
    if not rec.log.retrieval_log and not complete:
        return None  # a hand-made record without a log: nothing to compare with
    pages, sites, failed = _retrieved(rec)
    cited = [(e.id, e.source_url) for e in rec.evidence if e.enabled]
    cited += [("base_rate", u.rstrip(".,;")) for u in _URL.findall(rec.base_rate.source or "")]
    bad = []
    for name, url in cited:
        key = normalise_url(url)
        if key in pages:
            continue
        site_seen = bool(source_domain(url)) and source_domain(url) in sites
        why = "its only fetch failed" if key in failed else "other pages of that site are" if site_seen else ""
        if complete:  # D-87.5: the run's log is the whole truth; a page it never opened or listed was not read
            bad.append(f"{name}: {url} was never opened or listed in this run" + (f" ({why})" if why else
                       " (no retrieval at all)" if not rec.log.retrieval_log else ""))
        elif why:
            warn.append(("source_not_in_log", f"{name}: {url} is not in the retrieval log ({why})"))
        else:
            bad.append(f"{name}: {url} was never retrieved (nor any page of its site)")
    return _fail("; ".join(bad)) if bad else _ok(f"{len(cited)} cited URLs against {len(pages)} retrieved pages")


def is_anchor_prior(rec: ForecastRecord) -> bool:
    """stale_anchor's prior is the task's anchor price: source "task anchor" and p0 = log.anchor_price (D-88.4, D-88.3)."""
    b, a = rec.base_rate, rec.log.anchor_price
    return (rec.mode == "stale_anchor" and (b.source or "").strip().lower() == "task anchor" and a is not None
            and abs(b.p0 - a) <= ARITH_TOL)


def snippet_only(rec: ForecastRecord) -> list:
    """D-88.4: ids of enabled evidence items whose page the run only saw LISTED in search results (a snippet), never opened.
    Such an item may claim only what the logged snippet says; L1 flags it (warning ``snippet_only``, ``snippet_only_rate``)
    and cannot judge the claim itself (that needs a reader: proposed for L2)."""
    opened, listed = set(), set()
    for r in rec.log.retrieval_log:
        st = (r.model_extra or {}).get("status")
        key = normalise_url(r.url)
        if st == "listed":
            listed.add(key)
        elif st not in ("error", "no_result"):
            opened.add(key)
    return [e.id for e in rec.evidence if e.enabled and normalise_url(e.source_url) in listed - opened]


def _check_base_rate_provenance(rec: ForecastRecord, outputs: Optional[list], warn: list) -> Optional[dict]:
    """D-87.5: a base rate comes from a tool output (a page, a search result, kalshi-tool, code output, a base-rate command)."""
    if not log_complete(rec):
        return None
    b = rec.base_rate
    if is_anchor_prior(rec):  # D-88.4: the ONLY exemption (FX2-S2: n <= 1 no longer passes in other modes)
        return _ok("stale_anchor prior: the task's anchor")
    pages, _, _ = _retrieved(rec)
    urls = [u.rstrip(".,;") for u in _URL.findall(b.source or "")]
    url_seen = any(normalise_url(u) in pages for u in urls)
    tools = producing_calls(rec.log.tool_calls)
    if not (url_seen or tools):
        return _fail(f"base rate (n = {b.n}, source {(b.source or '')[:80]!r}) came from no tool output: the run "
                     "opened no page and ran no tool that could produce it")
    if outputs is None:
        warn.append(("base_rate_count_unverified", "the run's tool outputs were not given: n was not looked for"))
        return _ok(f"{'source page retrieved' if url_seen else f'{len(tools)} producing tool calls'}; n not compared")
    if b.n is None or b.n <= 1:  # D-88.4 / FX2-S2: "1" occurs in almost any output, so it proves nothing; not a count
        return _fail(f"base rate n = {b.n}: a count of 1 or less is no reference class (only stale_anchor's anchor prior "
                     "may have n = 1); use the base-rate tool")
    if n_in_texts(b.n, outputs):
        return _ok(f"n = {b.n} occurs in a tool output of this run")
    return _fail(f"base rate n = {b.n} occurs in no tool output or retrieved page of this run ({len(outputs)} outputs); "
                 "use the resolved-data base-rate tool and copy its printed count")


def _check_base_rate_tool(rec: ForecastRecord, outputs: Optional[list], warn: list) -> Optional[dict]:
    """D-88.2/D-89 (method-v0.5): the base-rate block was filled by the runner from a logged base-rate answer (n, k, rate
    and query hash match one exactly), base_rate.n is the tool's n, and p0 agrees with that answer (``p0_consistent``).
    stale_anchor: p0 is the anchor (source "task anchor"). Only for runner-made records."""
    if not log_complete(rec):
        return None
    b = rec.base_rate
    if rec.mode == "stale_anchor":
        if is_anchor_prior(rec):
            return _ok("stale_anchor: p0 = the anchor")
        return _fail(f"stale_anchor: p0 {_fmt(b.p0)} (source {(b.source or '')[:40]!r}) is not the task's anchor "
                     f"{rec.log.anchor_price}: write p0 = the anchor, source \"task anchor\"")
    t = b.tool
    if t is None:
        return _fail("no runner-filled base-rate block (base_rate.tool): the run logged no base-rate answer to fill it "
                     "from; call the base-rate tool (D-88.2)")
    bad = []
    if b.n != t.n:
        bad.append(f"base_rate.n {b.n} is not the tool's n {t.n}")
    if outputs is None:
        warn.append(("base_rate_tool_unverified", "the run's tool outputs were not given: the block was not compared"))
        match = None
    else:
        match = next((o for o in base_rate_outputs(outputs, rec.as_of, rec.question.event_ticker) if o["n"] == t.n and o["n_yes"] == t.k
                      and o["p0"] == t.rate and o["query_hash"] == t.query_hash), None)
        if match is None:
            bad.append(f"no logged base-rate answer has n {t.n}, k {t.k}, rate {t.rate} and query {t.query_hash}")
    ref = match or {"p0": t.rate}
    if not p0_consistent(b.p0, ref):
        bad.append(f"p0 {_fmt(b.p0)} must be within {P0_TOL:g} of the tool's rate {_fmt(t.rate)}; "
                   "record any other adjustment as an evidence item with its own log_lr and reason")
    return _fail("; ".join(bad)) if bad else _ok(f"n {t.n}, k {t.k}, rate {_fmt(t.rate)} = a logged answer (query {t.query_hash})")


SEARCH_TOOLS = ("websearch", "web_search", "news_search", "news-search")


def is_search(tool: Any, inp: Any = None) -> bool:
    """A research step (D-88.3): a web search or a news search (G0's native call, or B's tool)."""
    low = str(tool or "").lower()
    if low in SEARCH_TOOLS:
        return True
    from .provenance import is_news_search_call  # F3-S3: the call itself, not any text that contains "news-search"
    return is_news_search_call(tool, inp)


def _check_research_step(rec: ForecastRecord) -> Optional[dict]:
    """D-88.3: a stale_anchor record needs >= 1 search before it is written (copying the anchor unread is not a forecast).
    Only runner-made records (their tool log is complete)."""
    if rec.mode != "stale_anchor" or not log_complete(rec):
        return None
    calls = rec.log.tool_calls
    end = len(calls)  # G0 submits its record in the final reply, after the logged calls.
    written_at = None
    for index, call in enumerate(calls):
        if call.tool.lower() in ("write", "edit", "multiedit") and (call.model_extra or {}).get("is_error", False) is False:
            path = call.input.get("file_path") if isinstance(call.input, dict) else None
            if isinstance(path, str) and path.replace("\\", "/").rsplit("/", 1)[-1] == "record.json":
                end = index
                written_at = call.at
    if end == len(calls) and rec.log.runner_id.startswith('frontier:') and rec.log.method_version == METHOD_VERSION:
        return _fail('stale_anchor record has no successful record.json Write or Edit in its tool log')
    n = 0
    for call in calls[:end]:
        extra = call.model_extra or {}
        if not is_search(call.tool, call.input) or extra.get('is_error', False) is not False:
            continue
        finished = extra.get('result_at')
        if written_at and finished and parse_utc(finished) > parse_utc(written_at):
            continue
        n += 1
    return _ok(f"{n} searches") if n else _fail("stale_anchor record written without a search or news-search call (D-88.3)")


def _check_change_log(rec: ForecastRecord) -> Optional[dict]:
    log = rec.change_log
    if not log:
        return None
    bad, enabled = [], {e.id: e.enabled for e in rec.evidence}
    for i, c in enumerate(log):
        if i and parse_utc(c.as_of) <= parse_utc(log[i - 1].as_of):
            bad.append(f"entry {i + 1}: as_of {c.as_of} is not after {log[i - 1].as_of}")
        if i and not abs(c.q_before - log[i - 1].q_after) <= ARITH_TOL:
            bad.append(f"entry {i + 1}: q_before {_fmt(c.q_before)} != the previous q_after {_fmt(log[i - 1].q_after)}")
        later_out = {x for e in log[i + 1:] for x in e.evidence_removed}
        later_in = {x for e in log[i + 1:] for x in (*e.evidence_added, *e.evidence_changed)}
        for x in (*c.evidence_added, *c.evidence_changed):
            if x not in enabled and x not in later_out:
                bad.append(f"entry {i + 1}: evidence {x} does not exist")
        for x in c.evidence_removed:
            if enabled.get(x) and x not in later_in:
                bad.append(f"entry {i + 1}: removed evidence {x} is still enabled")
    if parse_utc(log[-1].as_of) > parse_utc(rec.as_of):
        bad.append(f"the last entry's as_of {log[-1].as_of} is after the record's {rec.as_of}")
    if not abs(log[-1].q_after - rec.q) <= ARITH_TOL:
        bad.append(f"the last q_after {_fmt(log[-1].q_after)} != q {_fmt(rec.q)}")
    return _fail("; ".join(bad)) if bad else _ok(f"{len(log)} entries chain to q = {_fmt(rec.q)}")


def _check_direction(rec: ForecastRecord) -> Optional[dict]:
    if not rec.evidence:
        return None
    bad = []
    for e in rec.evidence:
        ok = ((e.direction == "up" and e.log_lr > 0) or (e.direction == "down" and e.log_lr < 0)
              or (e.direction == "neutral" and e.log_lr == 0))
        if not ok:
            bad.append(f"{e.id}: direction {e.direction} but log_lr = {_fmt(e.log_lr)}")
    return _fail("; ".join(bad)) if bad else _ok(f"{len(rec.evidence)} items consistent")


def _check_mode(rec: ForecastRecord, warn: list) -> dict:
    lg, bad = rec.log, []
    if rec.mode == "hidden_price":
        if lg.market_price_seen is not None:
            bad.append(f"hidden_price but market_price_seen = {lg.market_price_seen}")
        if lg.anchor_price is not None:
            bad.append(f"hidden_price but anchor_price = {lg.anchor_price}")
    elif rec.mode == "stale_anchor":
        if lg.market_price_seen is not None:
            bad.append(f"stale_anchor but market_price_seen = {lg.market_price_seen} (the price at as_of is the target)")
        if lg.anchor_price is None:
            bad.append("stale_anchor but no anchor_price")
        elif not abs(rec.updates.prior - lg.anchor_price) <= ARITH_TOL:
            what = f"updates.prior {_fmt(rec.updates.prior)} is not the anchor price {_fmt(lg.anchor_price)}"
            if re.search(r"\b(?:prior|anchor)\b", rec.notes or "", re.I):
                warn.append(("prior_not_anchor", f"{what}; notes give a reason"))
            else:
                bad.append(f"{what}, and notes give no reason")
        if lg.anchor_as_of is None:
            bad.append("stale_anchor but no anchor_as_of")
        elif parse_utc(lg.anchor_as_of) >= parse_utc(rec.as_of):
            rel = "after" if parse_utc(lg.anchor_as_of) > parse_utc(rec.as_of) else "equal to"
            bad.append(f"anchor_as_of {lg.anchor_as_of} is {rel} as_of {rec.as_of}")
        else:
            old = [e.id for e in rec.evidence if e.enabled and e.log_lr and e.published_at
                   and parse_when(e.published_at) <= parse_utc(lg.anchor_as_of)]
            if old:
                warn.append(("stale_evidence", f"{', '.join(old)}: published before the anchor ({lg.anchor_as_of}), "
                                               "so the anchor price already holds it"))
    elif rec.mode == "no_market":
        if lg.market_price_seen is not None:
            bad.append(f"no_market but market_price_seen = {lg.market_price_seen}")
        if rec.question.market_ticker:
            bad.append(f"no_market but market_ticker = {rec.question.market_ticker}")
    return _fail("; ".join(bad)) if bad else _ok(rec.mode)


def _check_coherence_declared(rec: ForecastRecord) -> Optional[dict]:
    if not rec.coherence:
        return None
    bad = []
    for c in rec.coherence:
        if not c.ok:
            bad.append(f"{c.related_question_id}: declared violated ({c.constraint})")
        if "self" in c.values and not abs(c.values["self"] - rec.q) <= ARITH_TOL:
            bad.append(f"{c.related_question_id}: values.self {_fmt(c.values['self'])} != q {_fmt(rec.q)}")
    return _fail("; ".join(bad)) if bad else _ok(f"{len(rec.coherence)} entries ok")


def _warnings(rec: ForecastRecord) -> list:
    warn = []
    if rec.log.method_version != METHOD_VERSION and not isinstance(rec, PartsRecord):
        warn.append(("method_version", f"{rec.log.method_version}, checked by {METHOD_VERSION}"))
    if rec.updates.prior_source == "decomposition" and rec.decomposition:
        shift = logit(clip(rec.decomposition.combined_p)) - logit(clip(rec.base_rate.p0))
        if abs(shift) > DECOMPOSITION_SHIFT:
            n = sum(1 for e in rec.evidence if e.enabled)
            warn.append(("decomposition_shift", f"the decomposition moves the prior by {_fmt(shift)} log-odds from p0 "
                         f"{_fmt(rec.base_rate.p0)}; that move is outside the source rules ({n} enabled evidence items)"))
    snip = snippet_only(rec)
    if snip:
        warn.append(("snippet_only", f"{', '.join(snip)}: the page was only listed by a search (snippet), never opened; "
                                     "the claim may say only what the snippet says"))
    enabled = [e for e in rec.evidence if e.enabled]
    if abs(sum(e.log_lr for e in enabled)) <= LARGE_UPDATE:
        for sign in (1.0, -1.0):
            push = _pushes(enabled, sign)
            if len(push) == 1 and sum(push.values()) > LARGE_UPDATE:
                d, v = next(iter(push.items()))
                warn.append(("offsetting_updates", f"{_fmt(sign * v)} from {d or 'an unnamed archived page'} alone, "
                                                   "offset by other items"))
    return warn


def check_record(rec: ForecastRecord, warn: Optional[list] = None, outputs: Optional[list] = None) -> dict:
    """All single-record checks except ``schema`` (the record already parsed) and ``task_match``. ``warn`` collects
    (name, detail) pairs. ``outputs``: the result texts of the run's producing tools (``provenance``), for
    ``base_rate_provenance``. A check that raises counts as failed for this record only."""
    out, warn = {}, warn if warn is not None else []
    for name, fn in (("arithmetic", _check_arithmetic), ("decomposition", _check_decomposition),
                     ("parts", lambda r: _check_parts(r, outputs)),
                     ("calibration", _check_calibration), ("source_dates", _check_source_dates),
                     ("base_rate", _check_base_rate), ("sources_retrieved", lambda r: _check_retrieved(r, warn)),
                     ("base_rate_provenance", lambda r: _check_base_rate_provenance(r, outputs, warn)),
                     ("base_rate_tool", lambda r: _check_base_rate_tool(r, outputs, warn)),
                     ("research_step", _check_research_step),
                     ("large_update_sources", _check_large_update),
                     ("evidence_direction", _check_direction), ("mode_consistency", lambda r: _check_mode(r, warn)),
                     ("coherence_declared", _check_coherence_declared), ("change_log", _check_change_log)):
        res = _guarded(fn, rec)
        if res is not None:
            out[name] = res
    try:
        warn += _warnings(rec)
    except Exception as e:  # a warning is never worth a crash; the checks above already judge the record
        warn.append(("warnings", f"could not be computed: {type(e).__name__}: {str(e)[:200]}"))
    return out


def _guarded_list(fn, *args) -> list:
    try:
        return fn(*args)
    except Exception:  # a metric is never worth a crash
        return []


def _guarded(fn, *args) -> Optional[dict]:
    try:
        return fn(*args)
    except Exception as e:  # one odd record must not stop the batch (M1-S5)
        return _fail(f"the check raised {type(e).__name__}: {str(e)[:200]}")


# --------------------------------------------------------------------------- the record against its task

def load_task_index(path: Union[str, Path]) -> dict:
    """Agent views from a bank folder (``tasks/*.jsonl``) or one tasks file, by task_id."""
    from .bank.tasks import read_tasks
    p = Path(path)
    tasks = read_tasks(p) if p.is_dir() else [obj for _, obj in iter_jsonl(p) if isinstance(obj, dict)]
    return {t["task_id"]: t for t in tasks}


def _task_of(rec: ForecastRecord, tasks: dict) -> Optional[dict]:
    """By record_id (``<task_id>`` or ``<task_id>|<runner>``), else the one task on the same market and mode."""
    t = tasks.get(rec.record_id) or tasks.get(rec.record_id.split("|")[0])
    if t is None:
        same = [x for x in tasks.values() if x["market_id"] == rec.question.question_id and x["mode"] == rec.mode]
        t = same[0] if len(same) == 1 else None
    return t


def _check_task(rec: ForecastRecord, tasks: dict, warn: list) -> dict:
    from .bank.tasks import question_block
    t = _task_of(rec, tasks)
    if t is None:
        return _fail("no task for this record (by record_id, or by market and mode)")
    bad, words = [], lambda x: " ".join(x.split()) if isinstance(x, str) else x
    if rec.mode != t["mode"]:
        bad.append(f"mode {rec.mode}, task {t['mode']}")
    if parse_utc(rec.as_of) != parse_utc(t["as_of"]):
        bad.append(f"as_of {rec.as_of}, task {t['as_of']}")
    got = rec.question.model_dump(mode="json")
    for k, want in question_block(t).items():
        if k == "edge_cases":
            if [words(x) for x in got[k]] != [words(x) for x in want]:
                warn.append(("task_match", "question.edge_cases differ from the task's"))
        elif words(got[k]) != words(want):
            bad.append(f"question.{k} {str(got[k])[:80]!r}, task {str(want)[:80]!r}")
    vis, anc = t.get("visible_price") or {}, t.get("anchor") or {}
    for k, want in (("market_price_seen", vis.get("price")), ("anchor_price", anc.get("price"))):
        v = getattr(rec.log, k)
        if v is None and want is not None and k == "market_price_seen":
            warn.append(("task_match", f"market_price_seen is null, but the task showed {_fmt(want)}"))
        elif (v is None) != (want is None) or (v is not None and abs(v - want) > ARITH_TOL):
            bad.append(f"{k} {v}, task {want}")
    at = rec.log.anchor_as_of
    if (at is None) != (anc.get("at") is None) or (at and parse_utc(at) != parse_utc(anc["at"])):
        bad.append(f"anchor_as_of {at}, task {anc.get('at')}")
    return _fail(f"{t['task_id']}: " + "; ".join(bad)) if bad else _ok(t["task_id"])


# --------------------------------------------------------------------------- family checks

def _add(results: dict, idx: int, name: str, ok: bool, detail: str) -> None:
    cur = results[idx].get(name)
    if cur is None:
        results[idx][name] = {"ok": ok, "detail": detail}
    else:
        cur["ok"] = cur["ok"] and ok
        cur["detail"] = f"{cur['detail']}; {detail}"


def check_families(records: Sequence[Optional[ForecastRecord]]) -> dict:
    """Family checks over a batch. ``records`` is indexed like the report (None = failed schema).
    Returns {index: {check_name: {"ok", "detail"}}} for records that took part in a comparison."""
    groups: dict = defaultdict(list)
    for i, r in enumerate(records):
        if r is None or not r.question.family_id or r.question.family_relation is None:
            continue
        key = (r.question.family_id, r.log.runner_id, parse_utc(r.as_of).date().isoformat())
        groups[key].append(i)

    results: dict = defaultdict(dict)
    for (fam, _runner, _day), idxs in groups.items():
        latest: dict = {}
        for i in idxs:   # latest per question_id: by as_of, ties -> later in the file
            qid = records[i].question.question_id
            if qid not in latest or parse_utc(records[i].as_of) >= parse_utc(records[latest[qid]].as_of):
                latest[qid] = i
        members = sorted(latest.values())

        # implications (conjunction, primary_general, subset)
        for i in members:
            r = records[i]
            for imp in r.question.family_relation.implies:
                j = latest.get(imp.question_id)
                if j is None or j == i:
                    continue
                name = _IMPLIES_CHECK[imp.kind]
                qi, qj = r.q, records[j].q
                ok = qi <= qj + COHERENCE_TOL
                detail = (f"q({r.question.question_id}) {_fmt(qi)} {'<=' if ok else '>'} "
                          f"q({imp.question_id}) {_fmt(qj)}")
                _add(results, i, name, ok, detail)
                _add(results, j, name, ok, detail)

        # ladders
        ladders: dict = defaultdict(list)
        for i in members:
            lad = records[i].question.family_relation.ladder
            if lad is not None:
                ladders[lad.ladder_id].append(i)
        for lid, rungs in ladders.items():
            if len(rungs) < 2:
                continue
            dirs = {records[i].question.family_relation.ladder.monotone for i in rungs}
            if len(dirs) > 1:
                for i in rungs:
                    _add(results, i, "coh_ladder", False,
                         f"ladder {fam}/{lid}: mixed monotone declarations {sorted(dirs)}")
                continue
            mono = dirs.pop()
            rungs = sorted(rungs, key=lambda i: records[i].question.family_relation.ladder.order_key)
            viol = defaultdict(list)
            for a in range(len(rungs)):
                for b in range(a + 1, len(rungs)):
                    i, j = rungs[a], rungs[b]
                    ki = records[i].question.family_relation.ladder.order_key
                    kj = records[j].question.family_relation.ladder.order_key
                    if ki == kj:
                        continue
                    qi, qj = records[i].q, records[j].q
                    bad = (qi < qj - COHERENCE_TOL) if mono == "nonincreasing" else (qi > qj + COHERENCE_TOL)
                    if bad:
                        msg = (f"key {ki:g}: q {_fmt(qi)} vs key {kj:g}: q {_fmt(qj)} "
                               f"breaks {mono}")
                        viol[i].append(msg)
                        viol[j].append(msg)
            for i in rungs:
                if viol[i]:
                    _add(results, i, "coh_ladder", False, f"ladder {fam}/{lid}: " + "; ".join(viol[i]))
                else:
                    _add(results, i, "coh_ladder", True,
                         f"ladder {fam}/{lid}: {len(rungs)} rungs {mono}")

        # mutually exclusive groups
        excl: dict = defaultdict(list)
        for i in members:
            ex = records[i].question.family_relation.exclusive
            if ex is not None:
                excl[ex.group].append(i)
        for gname, outs in excl.items():
            if len(outs) < 2:
                continue
            facets = [records[i].question.family_relation.exclusive for i in outs]
            total = 0.0
            for i in outs:
                total += records[i].q
            flags = {f.exhaustive for f in facets}
            sizes = {f.n_outcomes for f in facets if f.n_outcomes is not None}
            label = f"group {fam}/{gname}: {len(outs)} outcomes sum to {_fmt(total)}"
            if len(flags) > 1:
                ok, detail = False, f"{label}; mixed exhaustive flags"
            elif len(sizes) > 1:
                ok, detail = False, f"{label}; mixed n_outcomes {sorted(sizes)}"
            elif sizes and len(outs) > next(iter(sizes)):
                ok, detail = False, f"{label}; more members than n_outcomes = {next(iter(sizes))}"
            elif flags == {True} and sizes and len(outs) == next(iter(sizes)):
                ok = abs(total - 1.0) <= EXHAUSTIVE_SUM_TOL
                detail = f"{label} (exhaustive: must be 1 +/- {EXHAUSTIVE_SUM_TOL:g})"
            else:
                ok = total <= 1.0 + COHERENCE_TOL
                note = " (exhaustive but incomplete or size unknown: checked <= 1 only)" if flags == {True} else ""
                detail = f"{label} (must be <= 1){note}"
            for i in outs:
                _add(results, i, "coh_exclusive", ok, detail)
    return dict(results)


# --------------------------------------------------------------------------- batch + report

def _schema_detail(err: Exception) -> str:
    if isinstance(err, ValidationError):
        parts = []
        for e in err.errors()[:10]:
            loc = ".".join(str(x) for x in e.get("loc", ())) or "(record)"
            parts.append(f"{loc}: {e.get('msg')}")
        more = len(err.errors()) - 10
        return "; ".join(parts) + (f"; ... {more} more" if more > 0 else "")
    return str(err)


def check_records(items: Iterable[Any], lines: Optional[Sequence[int]] = None,
                  tasks: Optional[dict] = None, outputs: Optional[dict] = None) -> dict:
    """Run L1 on a batch. ``items``: dicts, ForecastRecords, or Exceptions (unparseable lines). ``tasks``
    ({task_id: agent view}, ``load_task_index``): also compare each record with its task. ``outputs``
    ({record_id: [tool output texts]}): the run's producing tool outputs, for ``base_rate_provenance``.
    Returns {"summary": ..., "records": [...]} (see the module docstring)."""
    items = list(items)
    lines = list(lines) if lines is not None else list(range(1, len(items) + 1))
    parsed: list = []
    reports: list = []
    for item, line in zip(items, lines):
        rid = item.get("record_id") if isinstance(item, dict) else getattr(item, "record_id", None)
        rep = {"record_id": rid if isinstance(rid, str) and rid else f"line-{line}", "line": line,
               "question_id": None, "method_version": None, "pass": False, "checks": {}, "warnings": []}
        rec = None
        if isinstance(item, Exception):
            rep["checks"]["schema"] = _fail(f"not JSON: {item}")
        else:
            try:
                rec = item if isinstance(item, ForecastRecord) else record_from_dict(item)
                rep["checks"]["schema"] = _ok()
            except (ValidationError, TypeError, ValueError) as e:
                rep["checks"]["schema"] = _fail(_schema_detail(e))
        if rec is not None:
            rep["question_id"] = rec.question.question_id
            rep["method_version"] = rec.log.method_version
            warn: list = []
            rep["checks"].update(check_record(rec, warn, (outputs or {}).get(rec.record_id)))
            rep["snippet_only"] = _guarded_list(snippet_only, rec)
            rep["n_enabled_evidence"] = sum(1 for e in rec.evidence if e.enabled)
            if tasks is not None:
                rep["checks"]["task_match"] = _guarded(_check_task, rec, tasks, warn)
            rep["warnings"] = [{"check": n, "detail": d} for n, d in warn]
        parsed.append(rec)
        reports.append(rep)

    for i, fam in check_families(parsed).items():
        reports[i]["checks"].update(fam)
    _check_paired_news(parsed, reports)
    ids = Counter(r["record_id"] for r in reports)
    for rep, rec in zip(reports, parsed):
        if ids[rep["record_id"]] > 1:
            rep["warnings"].append({"check": "duplicate_record_id", "detail": f"{ids[rep['record_id']]} records"})
        rel = rec.question.family_relation if rec is not None else None
        if rel and (rel.ladder or rel.exclusive or rel.implies) and not set(rep["checks"]) & set(FAMILY_CHECKS):
            rep["warnings"].append({"check": "family_not_compared", "detail": "no related record in this batch"})
    for rep in reports:
        rep["pass"] = all(c["ok"] for c in rep["checks"].values())
    return {"summary": summarize(reports), "records": reports}


def _check_paired_news(records: list, reports: list) -> None:
    pairs = {}
    for i, rec in enumerate(records):
        if rec is None:
            continue
        arm = rec.log.runner_id.split(':', 1)[0]
        if arm in ('frontier', 'local'):
            key = rec.question.question_id, rec.mode, parse_utc(rec.as_of)
            pairs.setdefault(key, {}).setdefault(arm, []).append((i, rec.log.news_snapshot))
    for arms in pairs.values():
        if arms.keys() != {'frontier', 'local'}:
            continue
        members = arms['frontier'] + arms['local']
        hashes = {snapshot.sha256 if snapshot is not None else None for _, snapshot in members}
        if hashes == {None}:
            continue  # Logs predating registered snapshots have no digest to compare.
        check = (_ok('both comparison arms used the same news index SHA-256') if len(hashes) == 1
                 else _fail('comparison arm-mates used different or missing news index SHA-256 values'))
        for index, _ in members:
            reports[index]['checks']['paired_news_snapshot'] = check


def summarize(reports: Sequence[dict]) -> dict:
    per = {}
    for name in ALL_CHECKS:
        ran = [r["checks"][name]["ok"] for r in reports if name in r["checks"]]
        if ran:
            per[name] = {"n": len(ran), "n_ok": sum(ran), "pass_rate": sum(ran) / len(ran)}
    n = len(reports)
    n_pass = sum(1 for r in reports if r["pass"])
    versions = sorted({r["method_version"] for r in reports if r["method_version"]})
    with_ev = [r for r in reports if r.get("n_enabled_evidence")]
    snip = {"n_records": sum(1 for r in reports if r.get("snippet_only")),
            "rate": (sum(1 for r in with_ev if r.get("snippet_only")) / len(with_ev)) if with_ev else None,
            "n_items": sum(len(r.get("snippet_only") or ()) for r in reports),
            "item_rate": (sum(len(r.get("snippet_only") or ()) for r in reports) /
                          sum(r["n_enabled_evidence"] for r in with_ev)) if with_ev else None,
            "definition": "records (of those with enabled evidence) citing >= 1 page seen only as a search snippet; item_rate "
                          "= share of enabled evidence items"}
    return {"checker_method_version": METHOD_VERSION, "record_method_versions": versions, "snippet_only": snip,
            "n_records": n, "n_pass": n_pass, "pass_rate": (n_pass / n) if n else None,
            "n_schema_fail": sum(1 for r in reports if not r["checks"]["schema"]["ok"]),
            "checks": per,
            "warnings": dict(sorted(Counter(n for r in reports for n in {w["check"] for w in r["warnings"]}).items())),
            "tolerances": {"arith": ARITH_TOL, "large_update": LARGE_UPDATE,
                           "coherence": COHERENCE_TOL, "exhaustive_sum": EXHAUSTIVE_SUM_TOL,
                           "min_second_push": MIN_SECOND_PUSH}}


def outputs_for_batch(batch_dir: Union[str, Path], items: Iterable[Any]) -> dict:
    """{record_id: producing tool outputs} for the records of a stored batch: each record's run folder is the folder of
    its ``log.transcript_path`` (relative to the runs root) found under ``batch_dir``."""
    out = {}
    for obj in items:
        if not isinstance(obj, dict):
            continue
        tp = ((obj.get("log") or {}).get("transcript_path") or "") if isinstance(obj.get("log"), dict) else ""
        rid = obj.get("record_id")
        if not (tp and isinstance(rid, str)):
            continue
        folder = Path(batch_dir) / Path(tp).parent.name
        texts = tool_outputs_for_run(folder) if folder.is_dir() else None
        if texts is not None:
            out[rid] = texts
    return out


def check_file(path: Union[str, Path], tasks: Optional[Union[str, Path]] = None,
               runs: Optional[Union[str, Path]] = None) -> dict:
    items, lines = [], []
    for line, obj in iter_jsonl(path):
        items.append(obj)
        lines.append(line)
    return check_records(items, lines, load_task_index(tasks) if tasks else None,
                         outputs_for_batch(runs, items) if runs else None)


# --------------------------------------------------------------------------- command

def main(argv: Optional[Sequence[str]] = None) -> int:
    """``check`` command: L1 report for a JSONL file of records. Exit 0 all pass, 1 some fail,
    2 usage error. Without --out the full report goes to stdout; with --out the report is
    written there and only the summary is printed."""
    ap = argparse.ArgumentParser(prog="python -m implied.method check",
                                 description="L1 checks on forecast records (one JSON per line).")
    ap.add_argument("records", help="JSONL file of ForecastRecords")
    ap.add_argument("--tasks", help="a bank folder or tasks file: compare every record with its Task")
    ap.add_argument("--out", help="write the full report (JSON) here; print only the summary")
    ap.add_argument("--runs", help="the batch folder of these records: read each run's tool outputs for "
                                   "base_rate_provenance (without it, n is not looked for)")
    try:
        args = ap.parse_args(list(argv) if argv is not None else None)
    except SystemExit as e:
        return int(e.code or 0)
    path = Path(args.records)
    if not path.is_file():
        print(f"error: no such file: {path}", file=sys.stderr)
        return 2
    if args.tasks and not Path(args.tasks).exists():
        print(f"error: no such bank or tasks file: {args.tasks}", file=sys.stderr)
        return 2
    if args.runs and not Path(args.runs).is_dir():
        print(f"error: no such batch folder: {args.runs}", file=sys.stderr)
        return 2
    report = check_file(path, args.tasks, args.runs)
    if args.tasks and not load_task_index(args.tasks):
        print(f"error: no tasks in {args.tasks}", file=sys.stderr)
        return 2
    if report["summary"]["n_records"] == 0:
        print(f"error: no records in {path}", file=sys.stderr)
        return 2
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report["summary"], indent=2))
    else:
        print(json.dumps(report, indent=2))
    return 0 if report["summary"]["n_pass"] == report["summary"]["n_records"] else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
