"""Frozen news corpus for pastcasting (track D): GDELT GKG 15-minute files, BM25 index, as-of search, leak tests.

Everything here is data engineering. No model is called. The first-seen time of a document is the GKG file's
15-minute stamp (GDELT's processing time), never a page date. See ``docs/news/CORPUS.md``.
"""

from __future__ import annotations

NEWS_VERSION = "news-corpus-v0"
