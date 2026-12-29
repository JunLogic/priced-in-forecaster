"""Method v0 question bank (phase M2): live Kalshi questions sampled into strata and families, snapshotted into a
hash chain, and turned into agent tasks for three modes (forecast, hidden_price, stale_anchor) whose targets live in
a separate file that runners never read. See ``docs/method/BANK.md``.

Modules: ``kalshi_live`` (public read-only reader), ``sports`` (sports filter), ``strata`` (thin/liquid thresholds),
``families`` (ladders and siblings), ``question`` (question text from the market's wording), ``tasks`` (Task and
Target, the leak guard, writers, ``method tasks``), ``sample`` (the sampler and ``method sample``).
"""

BANK_VERSION = "bank-v0.3.1"  # bump on any change to sampling, strata, question text or the task schema (v0.3.1: the 2028 race fallback in twins.py; not "v0.4": a "0.4" in a task reads as a price to the leak guard)
