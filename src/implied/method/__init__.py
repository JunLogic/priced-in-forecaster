"""implied.method: the Bayesian forecasting method v0 (DESIGN_method_v0.md).

Markets are the scaffold, not the target: a frontier agent (later a local model) runs the method
in a harness and writes one JSON *forecast record* per question; we score the records with three
layers (L1 deterministic checks now, L2 KL vs the price at t+7, L3 outcomes).

Modules (M1 = this core; later phases add their own, see the BRIEF's package contract):

* :mod:`implied.method.version`    METHOD_VERSION (bump on any skill/schema/arithmetic change)
* :mod:`implied.method.schema`     ForecastRecord and its parts, JSONL io, time parsing
* :mod:`implied.method.arithmetic` logit/expit/clip, decomposition formulas, H1 form, recompute()
* :mod:`implied.method.l1`         the L1 checker (per-record report + summary) and ``check`` command
* :mod:`implied.method.commands`   the CLI registry COMMANDS = {"name": "module:function"}
* :mod:`implied.method.cli`        ``python -m implied.method <command> ...``

The skill itself is ``.claude/skills/bayes-forecast/SKILL.md`` at the repo root.

This ``__init__`` deliberately imports nothing but the version constant, so subpackages built
in parallel (``bank``, ``runners``, ...) stay independent and importing the package is cheap.
"""

from .version import METHOD_VERSION

__all__ = ["METHOD_VERSION"]
