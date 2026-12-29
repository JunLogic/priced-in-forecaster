"""implied: a market-implied inference engine.

Layers (see the specification for the mathematics):

* :mod:`implied.logic`: worlds, coherence, identification bounds, exact recipes, max-entropy.
* :mod:`implied.pricing`: quotes to probability intervals, recalibration, rates and options.
* :mod:`implied.inference`: structural Monte Carlo and the orchestration engine.
* :mod:`implied.data`: canonical records, as-of store, Polymarket/Kalshi adapters.
* :mod:`implied.nl`: retrieval, LLM providers, the planner and plan validation.
* :mod:`implied.eval`: metrics, E1 price-path test, outcome backtests, synthetic universes.
* :mod:`implied.forecaster`: the superforecaster: tasks, model-spec language, best-of-N gate, GRPO.
"""

__version__ = "0.2.1"
