"""The same as-of BM25 as ``search.search``, computed from postings in memory. For batch runs over the full index.

Why: ``search.search`` reads every candidate row and stops at ``MAX_CANDIDATES`` = 400,000 rows. On the full index (about
8 million documents) a question with a common word ("state", "trump") has more candidates than that, so the cap silently
drops documents before ranking. This module has no cap: postings come from the FTS5 vocabulary table (exact term
frequencies per column), document frequencies and average length are counted over documents first seen before as_of only,
and the score formula, the tie-break and the as-of check are the ones in ``search.py``. ``cap`` reproduces the committed
behaviour, so relevance-v1 can be reported exactly as committed. Tests check both against ``search.search``.

``exact_search`` is the path of every news search in a run (since 21 Dec 2026). It needs the document table file
``<index>.docs.npz`` (id, first_seen and length of every document, about 0.1 GB instead of an 8.5 GB read), which
``ensure_doc_table`` writes once per index. The postings can count a word that ``search.py`` does not (the FTS tokeniser splits or
folds some letters), never the reverse for an ASCII term, so a posting score is an upper bound: documents are read in that order
and scored by ``search.score_row`` until no unread one can enter the top k. Hits and scores are those of ``_search_by_rows``.
"""

from __future__ import annotations

import math
import os
import re
import sqlite3
import zipfile
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from .index import connect
from .search import B, K1, ROW_COLS, W_ENTS, W_TITLE, W_URL, AsOfLeak, Hit, _iso, rank_key, score_row, to_hits
from .textnorm import key_terms

_WEIGHT = {"title_t": W_TITLE, "ents_t": W_ENTS, "url_t": W_URL}
_BIT = {"title_t": 1, "ents_t": 2, "url_t": 4}


DOC_TABLE_SUFFIX = ".docs.npz"
_ASCII_TERM = re.compile(r"[a-z0-9]+")
BLOCK = 64  # documents read at a time in exact_search


def doc_table_path(index) -> Path:
    return Path(str(index) + DOC_TABLE_SUFFIX)


def index_file_of(con: sqlite3.Connection) -> Optional[Path]:
    """The file behind a connection (None for an in-memory database)."""
    return next((Path(f) for _, name, f in con.execute("PRAGMA database_list") if name == "main" and f), None)


def _index_id(index) -> tuple[int, int]:
    st = Path(index).stat()
    return st.st_size, st.st_mtime_ns


@lru_cache(maxsize=1)
def _read_doc_table(path: str, table_id: tuple, index_id: tuple) -> Optional[tuple]:
    """The arrays (id, first_seen, dl), or None when the file is broken or belongs to another index. zip checks its CRC."""
    try:
        with np.load(path) as z:
            if tuple(int(x) for x in z["index_id"]) != index_id:
                return None
            ids, fs, dl = (z[c].astype(np.int64) for c in ("id", "first_seen", "dl"))
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return None
    return (ids, fs, dl) if len(ids) == len(fs) == len(dl) else None


def load_doc_table(index) -> Optional[tuple]:
    """(ids, first_seen, dl) of exactly this index file (size and time), else None."""
    p = doc_table_path(index)
    try:
        return _read_doc_table(str(p), _index_id(p), _index_id(index))
    except OSError:
        return None


def _doc_rows(con: sqlite3.Connection) -> np.ndarray:
    # NOT INDEXED: the table in row order, one sequential read
    return np.array(con.execute("SELECT id, first_seen, dl FROM docs NOT INDEXED ORDER BY id").fetchall(), dtype=np.int64).reshape(-1, 3)


def ensure_doc_table(index) -> Path:
    """Write the document table file of an index unless a valid one is there. Only reads the index."""
    out = doc_table_path(index)
    if load_doc_table(index) is not None:
        return out
    before = _index_id(index)
    con = connect(Path(index), readonly=True)
    try:
        rows = _doc_rows(con)
    finally:
        con.close()
    if _index_id(index) != before:
        raise RuntimeError(f"{index} changed while its document table was read")
    if len(rows) and (rows.min() < 0 or rows.max() >= 2**32):
        raise RuntimeError(f"{index}: ids, times or lengths do not fit 32 bits")
    tmp = out.with_name(f"{out.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as f:
            np.savez(f, index_id=np.array(before, dtype=np.int64), **{c: rows[:, i].astype(np.uint32) for i, c in enumerate(("id", "first_seen", "dl"))})
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)  # only there after a failure
    return out


def exact_search(con: sqlite3.Connection, qterms: Sequence[str], as_of: datetime, k: int, *, cap: Optional[int],
                 order: str = "lowest_id", info: Optional[dict] = None) -> Optional[list[Hit]]:
    """The hits of ``search._search_by_rows``, or None when this index has no document table file or a term is not plain ASCII."""
    index = index_file_of(con)
    table = load_doc_table(index) if index else None
    if table is None or not all(_ASCII_TERM.fullmatch(t) for t in qterms):
        return None
    fi = FastIndex(con, table)
    t_as = int(as_of.timestamp())
    cand, bound, _, df = fi.scores(qterms, t_as, cap=cap, newest=order == "newest_first")
    if info is not None:
        info.update(n_ranked=int(len(cand)), capped=fi.n_candidates > len(cand))
    if not len(cand) or k <= 0:
        return []
    n_docs, sum_dl = fi._corpus_stats(t_as, None)
    idf = {t: _idf(n_docs, df[t]) for t in qterms}
    ids, fs = fi.ids[cand], fi.first_seen[cand]
    rank = np.lexsort((ids, -fs, -bound))
    best: list = []
    for a in range(0, len(rank), BLOCK):
        block = rank[a:a + BLOCK]
        if len(best) == k and rank_key(best[-1]) < (-float(bound[block[0]]), -int(fs[block[0]]), int(ids[block[0]])):
            break  # every unread document has at most its bound
        rows = con.execute(f"SELECT {ROW_COLS} FROM docs d WHERE d.id IN ({','.join('?' * len(block))})", [int(ids[i]) for i in block]).fetchall()
        best = sorted(best + [score_row(r, qterms, idf, sum_dl / n_docs, t_as) for r in rows], key=rank_key)[:k]
    return to_hits(best, as_of)


def _idf(n_docs: int, df: int) -> float:
    return math.log(1 + (n_docs - df + 0.5) / (df + 0.5))


class FastIndex:
    """Read-only view of one index: document arrays plus a cache of term postings."""

    def __init__(self, con: sqlite3.Connection, table: Optional[tuple] = None):
        self.con = con
        con.execute("CREATE VIRTUAL TABLE IF NOT EXISTS temp.fts_inst USING fts5vocab('main', 'fts', 'instance')")
        self.ids, self.first_seen, self.dl = table if table is not None else _doc_rows(con).T
        self._post: dict = {}
        self._stats: dict = {}

    def postings(self, term: str) -> tuple:
        """(positions into self.ids, weighted tf, column bits) of every document holding ``term``."""
        if term not in self._post:
            rows = self.con.execute("SELECT doc, col FROM temp.fts_inst WHERE term = ?", (term,)).fetchall()  # one row per occurrence
            ids, at = np.unique(np.fromiter((r[0] for r in rows), np.int64, len(rows)), return_inverse=True)
            col = np.fromiter((_BIT[r[1]] for r in rows), np.int64, len(rows))
            tf, bits = np.zeros(len(ids)), np.zeros(len(ids), dtype=np.int8)
            for name, bit in _BIT.items():
                n = np.bincount(at[col == bit], minlength=len(ids))
                tf += _WEIGHT[name] * n
                bits |= np.where(n > 0, bit, 0).astype(np.int8)
            pos = np.searchsorted(self.ids, ids)
            known = pos < len(self.ids)
            known[known] = self.ids[pos[known]] == ids[known]  # a text row without its document counts for nothing
            self._post[term] = (pos[known], tf[known], bits[known])
        return self._post[term]

    def _eligible(self, pos: np.ndarray, t_as: int, doc_mod: Optional[tuple]) -> np.ndarray:
        ok = self.first_seen[pos] < t_as
        if doc_mod:
            ok &= self.ids[pos] % int(doc_mod[0]) < int(doc_mod[1])
        return ok

    def _corpus_stats(self, t_as: int, doc_mod: Optional[tuple]) -> tuple:
        key = (t_as, doc_mod)
        if key not in self._stats:
            ok = self._eligible(np.arange(len(self.ids)), t_as, doc_mod)
            self._stats[key] = (int(ok.sum()), int(self.dl[ok].sum()))
        return self._stats[key]

    def df(self, terms: Sequence[str], as_of: datetime, doc_mod: Optional[tuple] = None) -> dict:
        t_as = int(as_of.timestamp())
        return {t: int(self._eligible(self.postings(t)[0], t_as, doc_mod).sum()) for t in terms}

    def scores(self, qterms: Sequence[str], t_as: int, *, doc_mod: Optional[tuple] = None, cap: Optional[int] = None,
               newest: bool = False) -> tuple:
        """(candidate positions, their scores, eligible postings per term, df per term). ``self.n_candidates``: how many before the cap.
        ``newest``: over the cap keep the newest documents instead of the lowest ids (``search.ORDERS``)."""
        n_docs, sum_dl = self._corpus_stats(t_as, doc_mod)
        post, df = {}, {}
        for t in qterms:
            pos, tf, bits = self.postings(t)
            ok = self._eligible(pos, t_as, doc_mod)
            post[t] = (pos[ok], tf[ok], bits[ok])
            df[t] = int(ok.sum())
        cand = np.unique(np.concatenate([p[0] for p in post.values()]))
        self.n_candidates = int(len(cand))
        if cap is not None and len(cand) > cap:
            cand = np.sort(cand[np.lexsort((-self.ids[cand], -self.first_seen[cand]))[:cap]]) if newest else cand[:cap]
        score = np.zeros(len(cand))
        if not len(cand):
            return cand, score, post, df
        norm = K1 * (1 - B + B * self.dl[cand] / (sum_dl / n_docs))
        for t in qterms:
            pos, tf, _ = post[t]
            keep = pos <= cand[-1]
            at = np.searchsorted(cand, pos[keep])
            score[at] += _idf(n_docs, df[t]) * tf[keep] * (K1 + 1) / (tf[keep] + norm[at])
        return cand, score, post, df

    def search(self, terms: Sequence[str], as_of: datetime, k: int = 10, *, doc_mod: Optional[tuple] = None,
               cap: Optional[int] = None) -> tuple[list[Hit], dict]:
        """Top-k hits and {n_docs, n_candidates, df, title_terms: per hit}. ``cap``: keep only the first ``cap``
        eligible candidates in row-id order (what the committed ``LIMIT`` does)."""
        t_as = int(as_of.timestamp())
        qterms = list(dict.fromkeys(terms))
        info: dict = {"n_docs": self._corpus_stats(t_as, doc_mod)[0], "n_candidates": 0, "df": {}, "title_terms": []}
        if not qterms or not info["n_docs"]:
            return [], info
        cand, score, post, info["df"] = self.scores(qterms, t_as, doc_mod=doc_mod, cap=cap)
        info["n_candidates"] = self.n_candidates
        if not len(cand):
            return [], info
        fs = self.first_seen[cand]
        order = np.lexsort((self.ids[cand], -fs, -score))[:k]
        hits = []
        for i in order:
            p = cand[i]
            if self.first_seen[p] >= t_as:
                raise AsOfLeak(f"doc {int(self.ids[p])} at or after as_of")
            matched, core, title = [], [], []
            for t in qterms:
                pos, _, bits = post[t]
                j = int(np.searchsorted(pos, p))
                if j < len(pos) and pos[j] == p:
                    matched.append(t)
                    if bits[j] & 3:
                        core.append(t)
                    if bits[j] & 1:
                        title.append(t)
            did = int(self.ids[p])
            url, dom, ttl, fs_db = self.con.execute("SELECT url, domain, title, first_seen FROM docs WHERE id = ?", (did,)).fetchone()
            if fs_db >= t_as:
                raise AsOfLeak(f"doc {did} at or after as_of")
            hits.append(Hit(did, float(score[i]), url, dom, ttl, _iso(fs_db), matched, core))
            info["title_terms"].append(title)
        return hits, info

    def search_question(self, question: str, as_of: datetime, k: int = 10, **kw) -> tuple[list[Hit], dict]:
        return self.search(key_terms(question), as_of, k, **kw)
