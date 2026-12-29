"""Frozen settings of the corpus. Changing any value changes the plan, so the plan hash is recorded in the manifest.

The plan is a function of these constants only (no question text, no outcome, no truth).
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

DEFAULT_ROOT = Path(r"E:\priced-in-pc\ccnews")
ROOT = Path(os.environ.get("IMPLIED_NEWS_ROOT", str(DEFAULT_ROOT)))

UTC = timezone.utc
SLOT = timedelta(minutes=15)

# As-of grid: 00:00 UTC every GRID_STEP_DAYS from GRID_START, never after GRID_END (D-49: nothing from 2026-12-01).
GRID_START = datetime(2026, 1, 6, tzinfo=UTC)
GRID_STEP_DAYS = 5
GRID_END = datetime(2026, 11, 30, tzinfo=UTC)
WINDOW_DAYS = 5  # GKG slots in [as_of - 5 d, as_of) are candidates for each as-of date
STRIDE = 4  # keep slots j = 0, 4, 8, ... counted back from as_of: one file per hour, the newest slot first

# Hard limits of the downloader.
CAP_BYTES = 60 * 10**9  # this workstream may not hold more than 60 GB
MIN_FREE_BYTES = 150 * 10**9  # and E: must keep at least 150 GB free after every file
RESERVE_BYTES = 12 * 10**6  # largest expected single file, checked before each request
SPACING_S = 1.0  # seconds between requests (audit: no refusals at 1 s)
USER_AGENT = "implied-news-corpus/0.1 (research, sequential, 1 request/s)"
GKG_URL = "https://data.gdeltproject.org/gdeltv2/{stamp}.gkg.csv.zip"

# Questions (eval/news_corpus/questions.json).
N_QUESTIONS = 300
SAMPLE_SEED = 20261212
SAMPLE_MIN_DATE = datetime(2026, 1, 1, tzinfo=UTC)
SAMPLE_MAX_DATE = GRID_END  # D-49
HORIZON_DAYS = 7  # as-of + 7 days must lie before the market's close time (the 7-day tasks)

# Incremental refresh (D-88.1): continuous 15-minute slots from the end of the frozen coverage (GRID_END) up to --until.
REFRESH_START = GRID_END  # first refreshed slot stamp 20261130000000; the frozen plan ends 2026-11-26
REFRESH_CAP_BYTES = 10 * 10**9  # hard cap for ALL refreshed GKG files together (the index copy is extra, see CORPUS.md)
REFRESH_SAFETY_LAG = timedelta(hours=2)  # --until is clamped to now - 2 h (GDELT may publish late)
REFRESH_MANIFEST = "refresh_manifest.jsonl"  # the frozen manifest.jsonl is never written by a refresh
FROZEN_SNAPSHOT_ID = "frozen-v1"

REPO_ROOT = Path(__file__).resolve().parents[3]
EVAL_DIR = REPO_ROOT / "eval" / "news_corpus"
