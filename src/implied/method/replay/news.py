"""Headlines for one replay date: strictly before it, from the 30 days before it."""

from __future__ import annotations

from datetime import datetime, timezone
from urllib.parse import urlsplit

from ...news.relevance_v2 import relevant_v2
from ...news.textnorm import key_terms, tokens
from ...outcomes import rules as R
from ...outcomes.news import RecentIndex, open_index  # noqa: F401  (open_index is used by the callers)

MOST, TOP, CHARS, SAME = 8, 80, 160, 0.6


def _near_copy(a: set, b: set) -> bool:
    return bool(a and b) and len(a & b) / min(len(a), len(b)) > SAME + 0.15 or bool(a | b) and len(a & b) / len(a | b) >= SAME


def headlines(index: RecentIndex, question: str, t: int, most: int = MOST) -> list[dict]:
    """At most ``most`` relevant headlines first seen before ``t``: best matches first in choosing, newest first in the result.
    One per site, near-copies left out. The search and the relevance rule are those of the outcome dataset."""
    terms = list(dict.fromkeys(key_terms(question)))
    hits, info = index.search(terms, datetime.fromtimestamp(t, timezone.utc), TOP)
    out, sites, seen_words = [], set(), []
    for hit, in_title in zip(hits, info["title_terms"]):
        title, site = R.clean(hit.title)[:CHARS].rstrip(), urlsplit(hit.url).netloc.lower().removeprefix("www.")
        words = set(tokens(title))
        if not title or site in sites or any(_near_copy(words, x) for x in seen_words):
            continue
        if not relevant_v2(terms, in_title, hit.matched_core, info["df"]):
            continue
        sites.add(site)
        seen_words.append(words)
        at = int(datetime.fromisoformat(hit.first_seen.replace("Z", "+00:00")).timestamp())
        out.append({"title": title, "site": site, "url": hit.url, "known_at": at})
        if len(out) == most:
            break
    return sorted(out, key=lambda x: (-x["known_at"], x["url"]))
