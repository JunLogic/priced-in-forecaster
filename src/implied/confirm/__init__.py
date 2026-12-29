"""Pipeline of the Kalshi confirmation (PR 6): contexts, frozen prompts, batching, the Haiku runner and the scorer.

Reading rules (see ``docs/build/KALSHI_PR6_PIPELINE.md``):

* ``contexts``, ``frozen``, ``parse``, ``batching``, ``runner`` and ``baselines`` never read a truth, an outcome or a
  settlement. They do not import :mod:`implied.data.kalshi_scorer`.
* ``scoring`` is the only module that reads truth prices and the only one that imports the scorer. It refuses to run
  without the runner's done marker and checks the hash of the predictions the runner wrote before.
"""
