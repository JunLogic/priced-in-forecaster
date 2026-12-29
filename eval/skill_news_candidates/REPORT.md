# Skill news search: newest-first candidates (21 Dec 2026, Prompt 85, WORKLIST_dec21c item 4)

**Skill only. NOT the pilot.** D-96.4 keeps the old 400,000-candidate cap for the whole preregistered pilot, which runs
from `priced-in-launch74` and does not use this branch.

## What changed
- `src/implied/news/search.py`: at most `MAX_CANDIDATES` = 400,000 documents are ranked. When a query can have more (the
  per-term document counts add up to more than 400,000), the NEWEST candidates are kept (`first_seen` descending, then id).
  Before, SQLite returned the first 400,000 rows in id order: the OLDEST documents of a broad query. When the cap cannot be
  reached, the SQL is the old one, unchanged. `order="lowest_id"` keeps the old behaviour (used by the fastsearch test that
  reproduces the committed limit). The CLI prints a `candidates` block: order, max, number ranked, capped yes/no.
- `src/implied/method/runners/local_tools.py`: `NEWS_SRC` is now this checkout's own `src`. Before, every news search ran
  the code of `E:\priced-in-pc\priced-in-ccnews` (branch news-corpus), whose `search()` is the same apart from this change, so
  a fix on this branch alone would not have reached the skill.
- Reports (`harness/page.py`, pack `news.search_rule`): the date line now says "newest-first candidates over 400,000 (skill
  change of 21 Dec 2026; before: the oldest)".

## Before/after on the real skill index (read-only)
Index `skill_data\news\index-20261129-s2.sqlite` (1,020,388 documents, 29 Nov to 21 Dec 2026), as_of 2026-12-21 08:00 UTC,
k = 8, key terms (as the skill searches). Queries: the 20 bench-2 market titles plus 7 broad questions of my own.

| | bench-2 (20) | broad (7) |
|---|---|---|
| same top 8 (doc ids and order) | **20 / 20** | **7 / 7** |
| queries over the cap | 0 | 0 |
| largest candidate count | 249,555 | 219,301 |

- **No query reached the cap on this index**, so the hits are the same, as required. The change is a safeguard here. It
  matters on the frozen fallback index (about 8 million documents, where 23 of 84 pilot queries hit the cap) or when the
  skill index spans more days.
- Times (median 2.0 s before, 1.5 s after on bench-2) are NOT a speed claim: the second run had a warm cache, and another
  session was using the PC.
- The effect over the cap is shown on synthetic indexes in `tests/test_news_newest_candidates.py`, against a reference
  written from scratch: newest-first gives the reference's top 10, the old order gives the old top 10, and the two differ.
  A day added to the index later (higher ids, older dates) is not treated as newest.

Files: `measure.py` (the script), `before.json` (old code, `skill-local-think` 7754df2), `after.json` (this branch).
