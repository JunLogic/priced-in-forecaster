"""The Qwen clue-reader test on the frozen Kalshi cohort (docs/build/QWEN_KALSHI_PREREG_DRAFT.md).

``probe``: the M1 memory probe for a local Qwen (base model and trained adapter). ``select``: the TUNE-only model
selection rule. ``cohort``: freeze checks, the Q and Q0 messages, and the one-look analysis built on the
confirmation's scorer (``implied.confirm.scoring``). Nothing here reads a cohort truth: the truth reads stay in
``scripts/qwen_test/score_qwen_cohort.py`` through ``implied.confirm.scoring``.
"""
