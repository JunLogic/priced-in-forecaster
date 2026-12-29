"""Exact layer: propositional logic, coherence, identification bounds, max-entropy."""

from .bounds import (
    Bounds,
    CoherenceResult,
    Decomposition,
    PricedEvent,
    check_coherence,
    exact_decomposition,
    probability_bounds,
)
from .formula import Formula, FormulaError, parse
from .maxent import IProjection, coherent_mids, i_projection, maxent_estimate
from .worlds import MAX_ATOMS, WorldSpace

__all__ = [
    "Bounds",
    "CoherenceResult",
    "Decomposition",
    "Formula",
    "FormulaError",
    "IProjection",
    "MAX_ATOMS",
    "PricedEvent",
    "WorldSpace",
    "check_coherence",
    "coherent_mids",
    "exact_decomposition",
    "i_projection",
    "maxent_estimate",
    "parse",
    "probability_bounds",
]
