"""Candidate retrieval as of a date (D-15).

BM25 over title (x2) + event title + rules. Term counts are cached per document after a guarded
read; **document frequencies, average
length and the candidate set are computed per view**, over markets listed by ``as_of`` and not
hidden. A market listed later cannot be retrieved and cannot influence IDF.

Then: same-event **sibling expansion** of the top events (ladders and fields need the whole
event), and an optional reciprocal-rank fusion with ``nomic-embed-text`` embeddings of the BM25
shortlist (when Ollama is up; embeddings are cached on disk by mode, model and title).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Optional

import numpy as np

from .data import AppView, LeakError, MarketData

__all__ = ["Hit", "BM25Index", "retrieve", "EmbeddingCache"]

_TOK = re.compile(r"[a-z0-9]+")
_STOP = set("""a an the will would be is are was were do does did there it its of in on at to for by before after
with and or not no than that this any who what when which how between from as end""".split())


def tokenize(text: str) -> list[str]:
    out = []
    for t in _TOK.findall(text.lower().replace("’", "'").replace("'s ", " ")):
        if t not in _STOP and len(t) > 1:
            out.append(t)
    return out


@dataclass
class Hit:
    market_id: str
    score: float
    rank: int
    via: str = "bm25"  # bm25 | sibling | embed


class BM25Index:
    """Cache term counts from guarded reads. Statistics are taken per view."""

    def __init__(self, data: MarketData, k1: float = 1.2, b: float = 0.75):
        self.data, self.k1, self.b = data, k1, b
        self.indexed = np.zeros(len(data.ids), dtype=bool)
        self.dl = np.zeros(len(data.ids), dtype=np.float32)
        self.postings: dict[str, dict[int, int]] = defaultdict(dict)
        self.lock = Lock()

    @classmethod
    def for_data(cls, data: MarketData) -> "BM25Index":
        idx = getattr(data, "_bm25", None)
        if idx is None:
            idx = cls(data)
            data._bm25 = idx
        return idx

    def scores(self, view: AppView, query: str, mask: np.ndarray) -> np.ndarray:
        n = int(mask.sum())
        s = np.zeros(len(self.data.ids), dtype=np.float64)
        if n == 0:
            return s
        with self.lock:
            for i in np.flatnonzero(mask & ~self.indexed):
                m = view.market(self.data.ids[i])
                event_title = (m.raw or {}).get("event_title", "")
                tokens = tokenize(f"{m.title} {m.title} {event_title} {(m.rules or '')[:300]}")
                self.dl[i] = len(tokens)
                for term, count in Counter(tokens).items():
                    self.postings[term][i] = count
                self.indexed[i] = True
            avgdl = float(self.dl[mask].mean()) or 1.0
            norm = self.k1 * (1 - self.b + self.b * self.dl / avgdl)
            for term in dict.fromkeys(tokenize(query)):
                matches = [(i, count) for i, count in self.postings.get(term, {}).items() if mask[i]]
                if not matches:
                    continue
                rows, counts = zip(*matches)
                rows = list(rows)
                tf = np.asarray(counts, dtype=np.float64)
                df = len(rows)
                idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
                s[rows] += idf * tf * (self.k1 + 1) / (tf + norm[rows])
        return s


class EmbeddingCache:
    """Mode, embedder model and text -> embedding vector, stored as JSON lines."""

    def __init__(self, path: Path, llm):
        self.path, self.llm = Path(path), llm
        self.vecs: dict[str, list[float]] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    d = json.loads(line)
                    self.vecs[d["k"]] = d["v"]
                except (ValueError, KeyError):
                    continue

    def get(self, mode: str, texts: dict[str, str]) -> dict[str, np.ndarray]:
        model = getattr(self.llm, "embed_model", "")
        keys = {mid: hashlib.sha256(json.dumps([mode, model, title]).encode()).hexdigest()
                for mid, title in texts.items()}
        missing = {key: texts[mid] for mid, key in keys.items() if key not in self.vecs}
        if missing:
            vs = self.llm.embed(list(missing.values()))
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                for k, v in zip(missing, vs):
                    self.vecs[k] = v
                    f.write(json.dumps({"k": k, "v": v}) + "\n")
        return {mid: np.asarray(self.vecs[key], dtype=float) for mid, key in keys.items() if key in self.vecs}


def _rrf(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    out: dict[str, float] = {}
    for r in rankings:
        for i, mid in enumerate(r):
            out[mid] = out.get(mid, 0.0) + 1.0 / (k + i + 1)
    return out


def retrieve(view: AppView, query: str, k: int = 30, expand_events: int = 8, max_per_event: int = 30,
             venues: Optional[list[str]] = None, embedder: Optional[EmbeddingCache] = None,
             shortlist: int = 100, force_ids: tuple[str, ...] = ()) -> list[Hit]:
    """Top-``k`` markets by BM25 (+ embedding RRF), then the visible siblings of the top events."""
    data = view.data
    mask = view.open_mask().copy()
    if venues:
        vs = set(venues)
        for i in np.flatnonzero(mask):
            mask[i] = view.market(data.ids[i]).venue in vs
    s = BM25Index.for_data(data).scores(view, query, mask)
    order = [int(i) for i in np.argsort(-s)[:shortlist] if s[i] > 0]
    ranked = [data.ids[i] for i in order]
    via = {mid: "bm25" for mid in ranked}
    if embedder is not None and ranked:
        try:
            texts = {m: view.market(m).title for m in ranked}
            ev = embedder.get(view.mode, texts)
            qv = np.asarray(embedder.llm.embed([f"search_query: {query}"])[0], dtype=float)
            sims = {m: float(v @ qv / (np.linalg.norm(v) * np.linalg.norm(qv) + 1e-9)) for m, v in ev.items()}
            emb_rank = sorted(sims, key=lambda m: -sims[m])
            fused = _rrf([ranked, emb_rank])
            ranked = sorted(fused, key=lambda m: -fused[m])
        except LeakError:
            raise
        except Exception:
            pass  # embeddings are optional: BM25 alone is the offline path
    for mid in force_ids:
        if not view.visible(mid) or (venues and view.market(mid).venue not in venues):
            raise ValueError(f"market {mid!r} is unavailable in this view")
    top = list(dict.fromkeys([*force_ids, *ranked[:k]]))
    score = {data.ids[i]: float(s[i]) for i in order}
    hits = [Hit(m, score.get(m, 0.0), r, via.get(m, "bm25")) for r, m in enumerate(top)]
    seen = set(top)
    events = {}
    for m in top:
        if len(events) >= expand_events:
            break
        ev = view.event_of(m)
        if ev:
            events.setdefault(ev, m)
    for anchor in events.values():
        sibs = [x for x in view.siblings(anchor) if x not in seen and mask[data.pos[x]]]
        sibs.sort(key=lambda x: -score.get(x, 0.0))
        for x in sibs[:max_per_event]:
            seen.add(x)
            hits.append(Hit(x, score.get(x, 0.0), len(hits), "sibling"))
    return hits
