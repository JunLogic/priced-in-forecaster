## Checks

- Determinism: the build was run twice from the same inputs; all four output files are byte-identical (SHA-256 above
  both times). Test (f) checks the seeded draw on synthetic data.
- D-54 guard: every task, target, hidden market, ladder sibling, candidate, removed key and pair passes
  `exclusions.check_*` at build time and in `tests/test_kalshi_train.py` (both venues; every id written in the files).
- The exclusion list covers the cohort's K3 neighbours and situation clusters: the cohort builder's own rule re-run
  for the 300 selected events gives the same 3,770 Kalshi and 81 Polymarket events as the file
  (`exclusion_cover_check.json`), and none of the TRAIN or TUNE events is on it.
- Truth: no truth value is read. Truth existence at as-of + 7 d is decided from price timestamps (the cohort builder's
  `eligible_pairs`); test (e) shows that function reads no price after the as-of window. Tasks carry `truth: null`.
- Dates: TRAIN as-of + 7 d <= 2026-08-31; TUNE as-of <= 2026-11-23, so every truth date is <= 2026-11-30. Stated
  deadlines (from the wording, D-52) can be later than 2026-12-01; they are text, not data from after the seal.

## Choices made (for review)

1. Each split's window world has the listed markets removed (`exclusions.training_world`) BEFORE the TF-IDF index is
   fitted, so excluded text does not shape the candidate search. The cohort fitted its index on all loaded markets; here
   "all loaded markets" means all allowed ones. This replaces listed candidates by the next-best allowed ones rather
   than leaving gaps.
2. Freshness (first market opened >= 2026-07-01) applies to TUNE only. Applied to TRAIN (as-of from 2025-07-01) it would
   leave almost nothing; the B-fit pool (D-64e) does not apply it either.
3. The signal-cohort twin step of the cohort (F8, a confirmation-specific freshness rule) is not applied: the prompt's
   rule list does not include it, and the training guard is D-54's list.
4. Seed 20261208 for every seeded step of this build (task draw, hidden-event draw); the cohort used 20261205.
5. labels_v1 (Polymarket) is not reused: other venue and other format. No cohort pair can be reused (all touch a
   listed market; asserted).
