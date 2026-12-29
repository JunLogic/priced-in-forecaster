"""Possible-world spaces.

A *world* is a truth assignment to every atom. A :class:`WorldSpace` keeps only
the worlds consistent with the logical constraints (hard knowledge such as
"Wilson can only become premier if the Coalition wins"). Every probability
distribution the engine reasons about is a distribution over these feasible
worlds, which makes coherence and identification questions linear algebra.

Exhaustive enumeration is exact and fast up to roughly 18 atoms (262k worlds).
Larger problems need column generation (see the specification, Section 5.7).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence, Union

import numpy as np

from .formula import Formula, FormulaError

__all__ = ["WorldSpace", "MAX_ATOMS"]

MAX_ATOMS = 18


@dataclass
class WorldSpace:
    atoms: list[str]
    constraints: list[Formula] = field(default_factory=list)
    worlds: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if len(set(self.atoms)) != len(self.atoms):
            raise FormulaError("Duplicate atom names")
        n = len(self.atoms)
        if n == 0:
            raise FormulaError("A world space needs at least one atom")
        if n > MAX_ATOMS:
            raise FormulaError(
                f"{n} atoms exceeds exhaustive limit {MAX_ATOMS}; use column generation"
            )
        self.constraints = [Formula(c) for c in self.constraints]
        codes = np.arange(2**n, dtype=np.int64)
        full = ((codes[:, None] >> np.arange(n)) & 1).astype(bool)
        keep = np.ones(full.shape[0], dtype=bool)
        for c in self.constraints:
            keep &= c.evaluate_worlds(full, self.atoms)
        self.worlds = full[keep]
        if self.worlds.shape[0] == 0:
            raise FormulaError("Logical constraints are contradictory: no feasible world")

    @classmethod
    def from_formulas(
        cls,
        formulas: Iterable[Union[str, Formula]],
        constraints: Sequence[Union[str, Formula]] = (),
        extra_atoms: Sequence[str] = (),
    ) -> "WorldSpace":
        atoms: list[str] = []
        for f in list(formulas) + list(constraints):
            for a in sorted(Formula(f).atoms):
                if a not in atoms:
                    atoms.append(a)
        for a in extra_atoms:
            if a not in atoms:
                atoms.append(a)
        return cls(atoms=atoms, constraints=[Formula(c) for c in constraints])

    @property
    def n_worlds(self) -> int:
        return int(self.worlds.shape[0])

    def indicator(self, formula: Union[str, Formula]) -> np.ndarray:
        """0/1 float vector over feasible worlds."""
        return Formula(formula).evaluate_worlds(self.worlds, self.atoms).astype(float)

    def describe_world(self, i: int) -> str:
        return " ".join(a if v else f"~{a}" for a, v in zip(self.atoms, self.worlds[i]))
