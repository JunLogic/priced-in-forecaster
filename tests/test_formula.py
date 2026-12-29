import numpy as np
import pytest

from implied.logic import Formula, FormulaError, WorldSpace


@pytest.mark.parametrize("text,env,expected", [
    ("A & ~B", {"A": True, "B": False}, True),
    ("A -> B", {"A": True, "B": False}, False),
    ("A -> B", {"A": False, "B": False}, True),
    ("A <-> B", {"A": True, "B": True}, True),
    ("A ^ B", {"A": True, "B": True}, False),
    ("A | B & C", {"A": False, "B": True, "C": False}, False),  # & binds tighter than |
    ("not A or B", {"A": True, "B": True}, True),
    ("A implies B implies C", {"A": True, "B": True, "C": False}, False),  # right associative
    ("exactly_one(A, B, C)", {"A": True, "B": False, "C": False}, True),
    ("exactly_one(A, B, C)", {"A": True, "B": True, "C": False}, False),
    ("at_most_one(A, B)", {"A": False, "B": False}, True),
    ("at_least_one(A, B)", {"A": False, "B": False}, False),
    ("true & A", {"A": True}, True),
])
def test_evaluate(text, env, expected):
    assert bool(Formula(text).evaluate(env)) is expected


def test_atoms_and_canonical():
    f = Formula("(W & ~P) | false")
    assert f.atoms == {"W", "P"}
    assert Formula("A&B") == Formula("A & B")


def test_hyphen_free_identifiers_do_not_swallow_arrow():
    assert Formula("A->B").atoms == {"A", "B"}


@pytest.mark.parametrize("bad", ["", "A &", "(A", "A B", "& A", "A -> ", "exactly_one()"])
def test_errors(bad):
    with pytest.raises(FormulaError):
        Formula(bad)


def test_vectorised_matches_scalar():
    space = WorldSpace(["A", "B", "C"])
    f = Formula("(A -> B) & ~C | exactly_one(A, C)")
    vec = f.evaluate_worlds(space.worlds, space.atoms)
    for i, w in enumerate(space.worlds):
        assert bool(vec[i]) == bool(f.evaluate(dict(zip(space.atoms, map(bool, w)))))


def test_world_space_constraints():
    s = WorldSpace(["A", "B", "C"], ["exactly_one(A, B, C)"])
    assert s.n_worlds == 3
    with pytest.raises(FormulaError):
        WorldSpace(["A"], ["A & ~A"])
    with pytest.raises(FormulaError):
        WorldSpace(["A"], ["B"])
