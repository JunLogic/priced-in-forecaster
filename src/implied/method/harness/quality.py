"""How much a news item can carry (harness-v0.4): original reporting or not, the same fact twice, already in a price."""

from __future__ import annotations

from typing import Optional

from ..l1 import registrable_domain, source_domain
from ..schema import parse_utc, parse_when
from .find import words

__all__ = ["AGGREGATORS", "is_aggregator", "source_name", "same_story", "in_price", "WEAK_FACTOR"]

WEAK_FACTOR = 0.5
SAME_STORY = 0.6
PRICE_LAG_S = 12 * 3600  # a price is taken to hold what was public at least this long before people were last active in the market

# Sites that mostly rewrite, collect or repost other outlets' reports. Proposed list, not measured; a missing site is not a
# compliment. MSN, Yahoo and AOL repost original articles under their own address.
AGGREGATORS = frozenset("""
archynewsy.com headtopics.com newsbreak.com biztoc.com bignewsnetwork.com menafn.com ground.news newsnow.co.uk newsnow.com
dailyhunt.in knowledia.com upstract.com allsides.com memeorandum.com realclearpolitics.com realclearpolling.com drudgereport.com
zerohedge.com world-today-news.com time.news newsdirectory3.com globalecho.org devdiscourse.com inshorts.com smartnews.com
flipboard.com feedly.com reddit.com digg.com pressreader.com newslocker.com newsexplorer.net beritaja.com
investing.com tradingview.com marketscreener.com finanznachrichten.de streetinsider.com msn.com aol.com yahoo.com opera.news
wn.com einnews.com einpresswire.com
mirage.news miragenews.com ibtimes.com ibtimes.co.uk ibtimes.com.au
""".split())


def is_aggregator(url: str) -> bool:
    from .explain import is_aggregator as listed_by_the_page  # the page's own list counts too, so both say the same
    if listed_by_the_page(url):
        return True
    d = source_domain(url)
    return d in AGGREGATORS or ".".join(d.split(".")[-2:]) in AGGREGATORS


def source_name(url: str) -> str:
    """The outlet's name where the page knows it, else its domain."""
    from .explain import SITES
    d = source_domain(url) or registrable_domain(url)
    return next((n for s, n in SITES.items() if d == s or d.endswith("." + s)), d)


def same_story(a: str, b: str) -> bool:
    """Two headlines or claims with mostly the same words (Jaccard of the content words)."""
    x, y = words(a), words(b)
    return bool(x and y) and len(x & y) >= 3 and len(x & y) / len(x | y) >= SAME_STORY


def in_price(published_at: str, price_alive_at: Optional[int]) -> bool:
    """Was this out well before the last time that people were certainly active in the market (``Snapshot.alive_at``)?"""
    if not price_alive_at:
        return False
    try:
        t = parse_utc(published_at) if "T" in published_at else parse_when(published_at)
    except (ValueError, TypeError):
        return False
    return t.timestamp() + PRICE_LAG_S <= int(price_alive_at)
