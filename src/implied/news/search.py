"""``news-search "<query>" --as-of <t>``: BM25 over documents first seen strictly before ``as_of``.

* Eligibility: ``docs.first_seen < as_of`` (unix seconds, GKG file stamp). Applied in SQL before anything is
  ranked, and re-checked on every returned hit (a failure raises ``AsOfLeak``).
* BM25 (k1=1.2, b=0.75) is computed here in python with N, average length and document frequencies counted ONLY over
  documents first seen before ``as_of``, so the ranking never depends on later documents. (FTS5's own bm25() would
  use whole-corpus statistics, which carry a trace of the future; FTS5 is used only to find candidates.)
* Field weights: a term in the title counts 2, in the entities 1, in the URL slug 1.
* Two ways to the same hits. ``_search_by_rows`` is the definition: it reads every candidate document (up to
  ``MAX_CANDIDATES``) and counts the whole corpus again in each call. On the 8.5 GB index that took 91 s per search in the
  scheduled pilot run of 20 Dec 2026. ``search`` therefore uses ``fastsearch.exact_search`` (posting lists plus the document table
  file that ``fastsearch.ensure_doc_table`` writes once per index, then the definition's own score on the best documents) when
  that file is there and the terms are plain ASCII; the tests compare the two.
* Candidates (``order``): at most ``MAX_CANDIDATES`` documents are ranked. ``lowest_id`` (the default, and the rule the
  preregistered pilot keeps, D-96.4) takes the first in id order, which are the OLDEST documents of a broad query.
  ``newest_first`` (the /forecast skill, 21 Dec 2026) keeps the newest: ``first_seen`` descending, then id descending. Below
  the cap both give the same hits.
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence

from . import config as C
from .index import connect
from .textnorm import key_terms, tokens

K1, B = 1.2, 0.75
W_TITLE, W_ENTS, W_URL = 2.0, 1.0, 1.0
MAX_CANDIDATES = 400_000
ROW_COLS = "d.id, d.url, d.domain, d.title, d.first_seen, d.title_t, d.ents_t, d.url_t, d.dl"
CANDIDATE_ORDER = "lowest_id"          # over the cap: the oldest candidates; the skill asks for "newest_first" (the newest)
ORDERS = ("newest_first", "lowest_id")


class AsOfLeak(AssertionError):
    """A returned document was first seen at or after as_of. Never catch and continue."""


@dataclass
class Hit:
    doc_id: int
    score: float
    url: str
    domain: str
    title: str
    first_seen: str  # ISO UTC of the file stamp
    matched: list  # query terms found in title, entities or URL slug
    matched_core: list  # ... found in title or entities only (what the coverage rule counts)


def parse_as_of(s: str) -> datetime:
    """ISO date or datetime; naive means UTC. A bare date means 00:00:00 UTC of that day."""
    s = s.strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(s)
    return dt.replace(tzinfo=C.UTC) if dt.tzinfo is None else dt.astimezone(C.UTC)


def _iso(ts: int) -> str:
    return datetime.fromtimestamp(ts, C.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def score_row(row: tuple, qterms: Sequence[str], idf: dict, avgdl: float, t_as: int) -> tuple:
    """(-score, first_seen, id, url, domain, title, matched, core) of one document row (``ROW_COLS``)."""
    did, url, dom, title, fs, tt, et, ut, dl = row
    if fs >= t_as:
        raise AsOfLeak(f"doc {did} first seen {_iso(fs)} >= as_of {_iso(t_as)}")
    ct, ce, cu = Counter(tt.split()), Counter(et.split()), Counter(ut.split())
    s, matched, core = 0.0, [], []
    for t in qterms:
        tf = W_TITLE * ct.get(t, 0) + W_ENTS * ce.get(t, 0) + W_URL * cu.get(t, 0)
        if tf:
            matched.append(t)
            if ct.get(t) or ce.get(t):
                core.append(t)
            s += idf[t] * tf * (K1 + 1) / (tf + K1 * (1 - B + B * dl / avgdl))
    return -s, fs, did, url, dom, title, matched, core


def rank_key(scored: tuple) -> tuple:
    """Best score first, then the newest, then the lowest id."""
    return scored[0], -scored[1], scored[2]


def to_hits(scored: list, as_of: datetime) -> list[Hit]:
    for x in scored:
        if x[1] >= int(as_of.timestamp()):
            raise AsOfLeak(f"doc {x[2]} at or after as_of")
    return [Hit(did, -ns, url, dom, title, _iso(fs), matched, core) for ns, fs, did, url, dom, title, matched, core in scored]


def search(con: sqlite3.Connection, query: str, as_of: datetime, k: int = 10, *,
           terms: Optional[Sequence[str]] = None, doc_mod: Optional[tuple] = None, order: Optional[str] = None,
           info: Optional[dict] = None) -> list[Hit]:
    """Top-k documents for ``query`` (tokens OR-ed), all first seen before ``as_of``.

    ``order``: which candidates are ranked when there are more than ``MAX_CANDIDATES`` (default ``CANDIDATE_ORDER``).
    ``info`` (a dict, filled in): ``order``, ``max_candidates``, ``n_ranked`` and ``capped`` (True when candidates were left out).

    ``doc_mod=(m, r)`` keeps only documents with ``id % m < r`` (a thinning used by the coverage curve; all statistics
    are then computed over the kept documents)."""
    order = order or CANDIDATE_ORDER
    if order not in ORDERS:
        raise ValueError(f"order must be one of {ORDERS}, not {order!r}")
    if info is not None:
        info.update(order=order, max_candidates=MAX_CANDIDATES, n_ranked=0, capped=False)
    qterms = list(dict.fromkeys(terms if terms is not None else tokens(query)))
    if qterms and doc_mod is None:
        from . import fastsearch  # it imports this module
        hits = fastsearch.exact_search(con, qterms, as_of, k, cap=MAX_CANDIDATES, order=order, info=info)
        if hits is not None:
            return hits
    return _search_by_rows(con, qterms, as_of, k, doc_mod, order, info)


def _search_by_rows(con: sqlite3.Connection, qterms: list, as_of: datetime, k: int, doc_mod: Optional[tuple] = None,
                    order: str = CANDIDATE_ORDER, info: Optional[dict] = None) -> list[Hit]:
    """The definition of the ranking (see the module text)."""
    mod = f" AND d.id % {int(doc_mod[0])} < {int(doc_mod[1])}" if doc_mod else ""
    t_as = int(as_of.timestamp())
    if not qterms:
        return []
    n_docs, sum_dl = con.execute("SELECT count(*), coalesce(sum(dl),0) FROM docs d WHERE d.first_seen < ?" + mod, (t_as,)).fetchone()
    if not n_docs:
        return []
    avgdl = sum_dl / n_docs
    idf, dfs = {}, {}
    for t in qterms:
        mt = '"' + t.replace('"', "") + '"'
        df = con.execute("SELECT count(*) FROM docs d WHERE d.id IN (SELECT rowid FROM fts WHERE fts MATCH ?) "
                         "AND d.first_seen < ?" + mod, (mt, t_as)).fetchone()[0]
        idf[t], dfs[t] = math.log(1 + (n_docs - df + 0.5) / (df + 0.5)), df
    match = " OR ".join('"' + t.replace('"', "") + '"' for t in qterms)
    # the candidates are the union of the terms' documents, so their count is at most the sum of the document counts
    may_cap = sum(dfs.values()) > MAX_CANDIDATES
    by = " ORDER BY d.first_seen DESC, d.id DESC" if may_cap and order == "newest_first" else ""
    rows = con.execute(f"SELECT {ROW_COLS} FROM docs d WHERE d.id IN (SELECT rowid FROM fts WHERE fts MATCH ?) AND d.first_seen < ?"
                       + mod + by + " LIMIT ?", (match, t_as, MAX_CANDIDATES)).fetchall()
    if info is not None:
        info.update(n_ranked=len(rows), capped=bool(may_cap and len(rows) >= MAX_CANDIDATES and con.execute(
            "SELECT count(*) > ? FROM docs d WHERE d.id IN (SELECT rowid FROM fts WHERE fts MATCH ?) AND d.first_seen < ?" + mod,
            (MAX_CANDIDATES, match, t_as)).fetchone()[0]))
    return to_hits(sorted((score_row(r, qterms, idf, avgdl, t_as) for r in rows), key=rank_key)[:k], as_of)


def search_question(con, question: str, as_of: datetime, k: int = 10, doc_mod: Optional[tuple] = None) -> list[Hit]:
    """Search with the key terms of a question (see ``textnorm.key_terms``)."""
    return search(con, question, as_of, k, terms=key_terms(question), doc_mod=doc_mod)


def cli_main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="news-search", description="BM25 over news first seen strictly before --as-of")
    ap.add_argument("query")
    ap.add_argument("--as-of", required=True, help="ISO date/time, UTC (a bare date is 00:00 UTC)")
    ap.add_argument("-k", type=int, default=10)
    ap.add_argument("--index", default=None, help="explicit index file (legacy; prefer --snapshot)")
    ap.add_argument("--snapshot", default=None, help="index snapshot id (default frozen-v1); see snapshot-info --list")
    ap.add_argument("--root", default=str(C.ROOT))
    ap.add_argument("--key-terms", action="store_true", help="drop stopwords/question words first (the coverage rule)")
    ap.add_argument("--order", choices=ORDERS, default=CANDIDATE_ORDER, help="which candidates are ranked over the cap")
    a = ap.parse_args(argv)
    root = Path(a.root)
    snap = None
    if a.index:
        ipath = Path(a.index)
    else:
        from . import snapshot as S
        sm = S.snapshot_meta(a.snapshot, root)
        ipath, snap = S.index_path(a.snapshot, root), {"id": sm["snapshot_id"], "sha256": sm["index_sha256"],
                                                      "covered_until": sm.get("covered_until")}
    con = connect(ipath, readonly=True)
    as_of = parse_as_of(a.as_of)
    info: dict = {}
    hits = (search(con, a.query, as_of, a.k, terms=key_terms(a.query), order=a.order, info=info) if a.key_terms
            else search(con, a.query, as_of, a.k, order=a.order, info=info))
    out = {"query": a.query, "as_of": as_of.isoformat(), "snapshot": snap, "n": len(hits), "candidates": info,
           "hits": [asdict(h) for h in hits]}
    if snap and snap["covered_until"] and as_of.isoformat() > snap["covered_until"].replace("Z", "+00:00"):
        out["warning"] = "as_of is later than the snapshot's covered_until: recent news is missing"
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return 0


def search_snapshot(query: str, as_of: datetime, k: int = 10, *, snapshot_id: Optional[str] = None,
                    root: Optional[Path] = None, key_terms: bool = False) -> dict:
    """Programmatic news-search against a named snapshot. Every result carries the snapshot id and index hash."""
    from . import snapshot as S
    sm = S.snapshot_meta(snapshot_id, root)
    con = connect(S.index_path(snapshot_id, root), readonly=True)
    try:
        hits = search_question(con, query, as_of, k) if key_terms else search(con, query, as_of, k)
    finally:
        con.close()
    return {"snapshot_id": sm["snapshot_id"], "snapshot_sha256": sm["index_sha256"], "query": query,
            "as_of": as_of.isoformat(), "hits": [asdict(h) for h in hits]}


def news_search_main() -> int:
    return cli_main()
