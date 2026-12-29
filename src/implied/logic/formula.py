"""Propositional formulas over market atoms.

A small, dependency-free parser for the boolean language the planner (LLM or
human) uses to express events and logical constraints, e.g.::

    W & ~P                      # coalition wins and Wilson is not premier
    P -> W                      # Wilson premier implies coalition wins
    exactly_one(LAB, LIB, OTH)  # partition of election winners
    ~(A & B)                    # mutual exclusion

Formulas evaluate vectorised over a boolean world matrix, which is what the
linear-programming and maximum-entropy layers need.

Grammar (lowest to highest precedence)::

    iff     := implies ('<->' implies)*
    implies := or ('->' implies)?          # right associative
    or      := xor ('|' xor)*
    xor     := and ('^' and)*
    and     := not ('&' not)*
    not     := ('~' | '!' | 'not') not | atom
    atom    := IDENT | 'true' | 'false' | '(' iff ')'
             | FUNC '(' iff (',' iff)* ')'
    FUNC    := exactly_one | at_most_one | at_least_one

Keywords ``and``, ``or``, ``not`` and ``implies`` are accepted as aliases.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping, Sequence, Union

import numpy as np

__all__ = ["Formula", "FormulaError", "parse", "Expr"]


class FormulaError(ValueError):
    """Raised for malformed formulas or unknown atoms."""


_TOKEN_RE = re.compile(
    r"\s*(?:(<->)|(->)|([A-Za-z_][A-Za-z0-9_.:]*)|(\()|(\))|(,)|([~!&|^]))"
)
_KEYWORDS = {"and": "&", "or": "|", "not": "~", "implies": "->", "iff": "<->", "xor": "^"}
_FUNCS = {"exactly_one", "at_most_one", "at_least_one"}
_CONSTS = {"true": True, "false": False, "TRUE": True, "FALSE": False, "True": True, "False": False}


@dataclass(frozen=True)
class Expr:
    """AST node. ``op`` is one of: var, const, not, and, or, xor, implies, iff, func."""

    op: str
    args: tuple = ()
    name: str = ""
    value: bool = False


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    pos = 0
    text = text.strip()
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if not m or m.end() == pos:
            raise FormulaError(f"Unexpected character at {pos}: {text[pos:pos + 10]!r}")
        tok = next(g for g in m.groups() if g is not None)
        tokens.append(_KEYWORDS.get(tok.lower(), tok) if tok.lower() in _KEYWORDS else tok)
        pos = m.end()
        while pos < len(text) and text[pos].isspace():
            pos += 1
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]):
        self.toks = tokens
        self.i = 0

    def peek(self) -> str | None:
        return self.toks[self.i] if self.i < len(self.toks) else None

    def take(self, expected: str | None = None) -> str:
        tok = self.peek()
        if tok is None:
            raise FormulaError("Unexpected end of formula")
        if expected is not None and tok != expected:
            raise FormulaError(f"Expected {expected!r}, got {tok!r}")
        self.i += 1
        return tok

    def parse(self) -> Expr:
        e = self.iff()
        if self.peek() is not None:
            raise FormulaError(f"Trailing tokens: {self.toks[self.i:]}")
        return e

    def iff(self) -> Expr:
        e = self.implies()
        while self.peek() == "<->":
            self.take()
            e = Expr("iff", (e, self.implies()))
        return e

    def implies(self) -> Expr:
        e = self.or_()
        if self.peek() == "->":
            self.take()
            return Expr("implies", (e, self.implies()))
        return e

    def or_(self) -> Expr:
        e = self.xor()
        while self.peek() == "|":
            self.take()
            e = Expr("or", (e, self.xor()))
        return e

    def xor(self) -> Expr:
        e = self.and_()
        while self.peek() == "^":
            self.take()
            e = Expr("xor", (e, self.and_()))
        return e

    def and_(self) -> Expr:
        e = self.not_()
        while self.peek() == "&":
            self.take()
            e = Expr("and", (e, self.not_()))
        return e

    def not_(self) -> Expr:
        if self.peek() in ("~", "!"):
            self.take()
            return Expr("not", (self.not_(),))
        return self.atom()

    def atom(self) -> Expr:
        tok = self.take()
        if tok == "(":
            e = self.iff()
            self.take(")")
            return e
        if tok in _CONSTS:
            return Expr("const", value=_CONSTS[tok])
        if tok in _FUNCS:
            self.take("(")
            args = [self.iff()]
            while self.peek() == ",":
                self.take()
                args.append(self.iff())
            self.take(")")
            return Expr("func", tuple(args), name=tok)
        if tok in {")", ",", "&", "|", "^", "->", "<->"}:
            raise FormulaError(f"Unexpected token {tok!r}")
        return Expr("var", name=tok)


BoolLike = Union[bool, np.ndarray]


def _eval(e: Expr, env: Mapping[str, BoolLike]) -> BoolLike:
    op = e.op
    if op == "var":
        if e.name not in env:
            raise FormulaError(f"Unknown atom {e.name!r}")
        return env[e.name]
    if op == "const":
        return e.value
    if op == "not":
        return np.logical_not(_eval(e.args[0], env))
    a = [_eval(x, env) for x in e.args]
    if op == "and":
        return np.logical_and(a[0], a[1])
    if op == "or":
        return np.logical_or(a[0], a[1])
    if op == "xor":
        return np.logical_xor(a[0], a[1])
    if op == "implies":
        return np.logical_or(np.logical_not(a[0]), a[1])
    if op == "iff":
        return np.equal(a[0], a[1])
    if op == "func":
        total = sum(np.asarray(x, dtype=int) for x in a)
        if e.name == "exactly_one":
            return np.equal(total, 1)
        if e.name == "at_most_one":
            return np.less_equal(total, 1)
        if e.name == "at_least_one":
            return np.greater_equal(total, 1)
    raise FormulaError(f"Unknown operator {op}")


def _atoms(e: Expr) -> set[str]:
    if e.op == "var":
        return {e.name}
    out: set[str] = set()
    for x in e.args:
        out |= _atoms(x)
    return out


def _to_str(e: Expr) -> str:
    if e.op == "var":
        return e.name
    if e.op == "const":
        return "true" if e.value else "false"
    if e.op == "not":
        return f"~{_to_str(e.args[0])}"
    if e.op == "func":
        return f"{e.name}({', '.join(_to_str(a) for a in e.args)})"
    sym = {"and": "&", "or": "|", "xor": "^", "implies": "->", "iff": "<->"}[e.op]
    return f"({_to_str(e.args[0])} {sym} {_to_str(e.args[1])})"


class Formula:
    """A parsed propositional formula.

    >>> f = Formula("W & ~P")
    >>> sorted(f.atoms)
    ['P', 'W']
    >>> bool(f.evaluate({"W": True, "P": False}))
    True
    """

    __slots__ = ("text", "expr", "atoms")

    def __init__(self, text: Union[str, "Formula"]):
        if isinstance(text, Formula):
            self.text, self.expr, self.atoms = text.text, text.expr, text.atoms
            return
        if not isinstance(text, str) or not text.strip():
            raise FormulaError("Formula must be a non-empty string")
        self.text = text.strip()
        self.expr = _Parser(_tokenize(self.text)).parse()
        self.atoms = frozenset(_atoms(self.expr))

    def evaluate(self, env: Mapping[str, BoolLike]) -> BoolLike:
        return _eval(self.expr, env)

    def evaluate_worlds(self, worlds: np.ndarray, atom_names: Sequence[str]) -> np.ndarray:
        """Evaluate over a (n_worlds, n_atoms) boolean matrix; returns a bool vector."""
        index = {a: i for i, a in enumerate(atom_names)}
        missing = self.atoms - index.keys()
        if missing:
            raise FormulaError(f"Formula {self.text!r} uses atoms not in the space: {sorted(missing)}")
        env = {a: worlds[:, index[a]] for a in self.atoms}
        out = _eval(self.expr, env)
        if isinstance(out, (bool, np.bool_)):
            return np.full(worlds.shape[0], bool(out))
        return np.asarray(out, dtype=bool)

    def canonical(self) -> str:
        return _to_str(self.expr)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"Formula({self.text!r})"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Formula) and self.canonical() == other.canonical()

    def __hash__(self) -> int:
        return hash(self.canonical())


def parse(text: Union[str, Formula]) -> Formula:
    return Formula(text)
