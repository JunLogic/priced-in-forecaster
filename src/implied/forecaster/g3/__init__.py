"""G3 stage-2 code (December 2026 held-out window): split use, event-balanced builder, supply counts, scorer, guards and
the December pull. Frozen by the stage-2 commit (docs/build/G3_PREREG_DRAFT.md §13, Amendment 1).

Only this package and ``scripts/g3/`` may import :data:`implied.forecaster.splits.G3` (tests/test_g3_split.py scans the
tree). Nothing here reads December data at import time or in tests: tests use synthetic stores under a temp dir.
"""
