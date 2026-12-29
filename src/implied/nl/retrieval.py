"""Candidate retrieval over markets open at the as-of time.

* :class:`TfidfRetriever`: word + character n-gram TF-IDF (scikit-learn), robust
  to tickers and short titles. No downloads, no GPU.
* :class:`EmbeddingRetriever`: optional dense retrieval with
  sentence-transformers if installed (``pip install implied[embeddings]``).
* :class:`HybridRetriever`: reciprocal-rank fusion of several retrievers.

Retrievers index whatever markets they are given; :func:`retrieve_as_of`
enforces the as-of filter through the store, so a market created after ``t``
can never be a candidate at ``t``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol, Sequence

import numpy as np

from ..data.models import Market
from ..data.store import MarketStore

__all__ = ["Hit", "Retriever", "TfidfRetriever", "EmbeddingRetriever", "HybridRetriever", "retrieve_as_of"]


@dataclass
class Hit:
    market: Market
    score: float
    rank: int


class Retriever(Protocol):
    def fit(self, markets: Sequence[Market]) -> "Retriever": ...  # pragma: no cover
    def search(self, query: str, k: int = 50) -> list[Hit]: ...  # pragma: no cover


class TfidfRetriever:
    def __init__(self, char_weight: float = 0.4):
        self.char_weight = char_weight
        self.markets: list[Market] = []

    def fit(self, markets: Sequence[Market]) -> "TfidfRetriever":
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.markets = list(markets)
        docs = [f"{m.title} {m.title} {m.rules} {m.category}" for m in self.markets]
        self.word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english", min_df=1)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)
        if docs:
            self.Xw = self.word.fit_transform(docs)
            self.Xc = self.char.fit_transform(docs)
        return self

    def scores(self, query: str) -> np.ndarray:
        if not self.markets:
            return np.zeros(0)
        sw = (self.Xw @ self.word.transform([query]).T).toarray().ravel()
        sc = (self.Xc @ self.char.transform([query]).T).toarray().ravel()
        return (1 - self.char_weight) * sw + self.char_weight * sc

    def search(self, query: str, k: int = 50) -> list[Hit]:
        s = self.scores(query)
        order = np.argsort(-s)[:k]
        return [Hit(self.markets[i], float(s[i]), r) for r, i in enumerate(order)]


class EmbeddingRetriever:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError as e:  # pragma: no cover - optional dependency
            raise ImportError("pip install sentence-transformers (or implied[embeddings])") from e
        self.model = SentenceTransformer(model_name)
        self.markets: list[Market] = []

    def fit(self, markets: Sequence[Market]) -> "EmbeddingRetriever":  # pragma: no cover - optional
        self.markets = list(markets)
        self.E = self.model.encode([m.text() for m in self.markets], normalize_embeddings=True)
        return self

    def search(self, query: str, k: int = 50) -> list[Hit]:  # pragma: no cover - optional
        q = self.model.encode([query], normalize_embeddings=True)[0]
        s = self.E @ q
        order = np.argsort(-s)[:k]
        return [Hit(self.markets[i], float(s[i]), r) for r, i in enumerate(order)]


class HybridRetriever:
    """Reciprocal-rank fusion: score = sum_r 1 / (c + rank_r)."""

    def __init__(self, retrievers: Sequence[Retriever], c: float = 60.0):
        self.retrievers, self.c = list(retrievers), c

    def fit(self, markets: Sequence[Market]) -> "HybridRetriever":
        for r in self.retrievers:
            r.fit(markets)
        return self

    def search(self, query: str, k: int = 50) -> list[Hit]:
        fused: dict[str, float] = {}
        by_id: dict[str, Market] = {}
        for r in self.retrievers:
            for h in r.search(query, k=max(k, 100)):
                fused[h.market.id] = fused.get(h.market.id, 0.0) + 1.0 / (self.c + h.rank + 1)
                by_id[h.market.id] = h.market
        order = sorted(fused, key=lambda i: -fused[i])[:k]
        return [Hit(by_id[i], fused[i], r) for r, i in enumerate(order)]


def retrieve_as_of(store: MarketStore, query: str, as_of: int, k: int = 50,
                   retriever: Optional[Retriever] = None, exclude: Sequence[str] = ()) -> list[Hit]:
    """Search only markets open at ``as_of`` (outcomes hidden)."""
    pool = [m for m in store.markets_open_at(as_of) if m.id not in set(exclude)]
    r = (retriever or TfidfRetriever()).fit(pool)
    return r.search(query, k=k)
