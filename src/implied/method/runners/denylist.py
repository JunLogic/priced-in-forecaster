"""The deny list: one JSON file (``config/denied_domains.json``) read by both runners and by the leak scanner.

``hidden_price`` and ``stale_anchor`` deny every group. ``forecast`` denies only ``FORECAST_GROUPS``: the price at as_of is
in the task, and a live market page (or an aggregator that shows it) would show a price NEWER than as_of, which the
no-change baseline does not have. ``match_url`` is the ONE URL test, used by the runners and by the leak scanner (M3-S4).
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional
from urllib.parse import unquote, urlsplit

__all__ = ["CONFIG", "DENIED_MODES", "FORECAST_GROUPS", "load", "domains_for", "host_of", "denied_by", "claude_rules",
           "path_rules", "match_url", "translate_host"]

CONFIG = Path(__file__).resolve().parents[1] / "config" / "denied_domains.json"
DENIED_MODES = ("hidden_price", "stale_anchor")
FORECAST_GROUPS = ("prediction_markets", "price_aggregators")  # v0.3: live prices on aggregators too (M3-S4)


@lru_cache(maxsize=4)
def load(path: Optional[str] = None) -> dict:
    return json.loads(Path(path or CONFIG).read_text(encoding="utf-8"))


def domains_for(mode: str) -> list[str]:
    """Registrable domains (and extra hosts outside them) denied in ``mode``, sorted, no duplicates."""
    d = load()
    groups = d["domains"] if mode in DENIED_MODES else {g: d["domains"][g] for g in FORECAST_GROUPS}
    doms = {x.lower() for g in groups.values() for x in g}
    everything = {x.lower() for g in d["domains"].values() for x in g}
    doms |= {h.lower() for h in d["hosts"]
             if not any(h == x or h.endswith("." + x) for x in everything)}  # kalshi.co, poly.market: market hosts
    return sorted(doms)


def host_of(url: str) -> str:
    s = (url or "").strip()
    if "://" not in s:
        s = "http://" + s
    try:
        return (urlsplit(s).hostname or "").lower().rstrip(".")
    except ValueError:
        return ""


def translate_host(host: str) -> str:
    """The site behind a Google Translate proxy host: ``kalshi-com.translate.goog`` -> ``kalshi.com`` ('--' is a '-')."""
    if not host.endswith(".translate.goog"):
        return host
    label = host[: -len(".translate.goog")]
    return label.replace("--", "\0").replace("-", ".").replace("\0", "-")


def match_url(url: str, doms: Iterable[str], patterns: Iterable[str] = ()) -> Optional[str]:
    """The domain (or ``pattern:<p>``) of ``doms`` / ``patterns`` that covers ``url`` or a bare host, else None. Subdomains
    count; so do a Google Translate proxy of a denied site and a denied site inside another URL (an archive copy, a proxy:
    ``web.archive.org/web/2026/https://kalshi.com/...``, ``r.jina.ai/kalshi.com``, ``?url=kalshi.com``)."""
    low = unquote((url or "").strip().lower())
    host = host_of(low)
    if not host:
        return None
    doms = [d.lower() for d in doms]
    for h in dict.fromkeys((host, translate_host(host))):
        for d in doms:
            if h == d or h.endswith("." + d):
                return d
    rest = low.split(host, 1)[-1]
    for d in doms:
        if re.search(rf"(?://|/|=|\.){re.escape(d)}(?:[/?:&#]|$)", rest):
            return d
    return next((f"pattern:{p}" for p in patterns if p in low), None)


def denied_by(url: str, mode: str) -> Optional[str]:
    """The domain or URL pattern that denies ``url`` in ``mode``, or None (``match_url`` with this mode's list; URL
    patterns count in the denied modes only)."""
    return match_url(url, domains_for(mode), load()["url_patterns"] if mode in DENIED_MODES else ())


def claude_rules(mode: str) -> list[str]:
    """``--disallowedTools`` rules: WebFetch per domain (bare, and ``*.`` for subdomains), Bash commands that name a
    denied domain and every network command in Bash. Claude Code checks deny rules before allow rules."""
    d, rules = load(), []
    for dom in domains_for(mode):
        rules += [f"WebFetch(domain:{dom})", f"WebFetch(domain:*.{dom})", f"Bash(*{dom}*)"]
    doms = domains_for(mode)
    rules += [f"WebFetch(domain:{h})" for h in d["hosts"] if any(h.endswith("." + x) for x in doms)]
    rules += [f"Bash({c} *)" for c in d["bash_network_commands"]]
    return rules


def path_rules(roots: Iterable) -> list[str]:
    """Deny rules for the places that hold prices: every bank (``tasks/forecast.jsonl`` shows prices, ``raw/`` and
    ``targets/`` hold all of them), the hash chains and the databases. Nothing outside the scratch folder is readable anyway
    (no prompt is ever answered); these rules say so explicitly, in every mode. ``//c/x`` is Claude Code's absolute path."""
    rules = [f"Read(//**/{d}/**)" for d in ("bank", "chain", "targets")] + ["Read(//**/*.db)"]
    for r in roots:
        p = Path(r).as_posix()
        absolute = f"/{p[0].lower()}{p[2:]}" if p[1:2] == ":" else p
        rules += [f"Read(/{absolute}/**)", f"Bash(*{absolute}*)", f"Bash(*{p}*)"]
    rules += [f"Bash(*{x}*)" for x in ("/bank/", "/chain/", "/targets/", "method/bank", "method/chain", "targets.jsonl",
                                       "snapshots.jsonl", "../", "priced-in-pc/kalshi", ".db")]  # .db: every database, by kind, not by name
    return list(dict.fromkeys(rules))
