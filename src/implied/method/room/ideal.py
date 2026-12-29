"""Two ideal agents who announce their probability in turn (Geanakoplos and Polemarchakis 1982), computed exactly.

A world is a list of states with whole-number weights (the common prior), one partition for each agent, an event, and the true state. The public set K holds the states
that nobody has ruled out in public. The speaker says P(event | own cell and K). Everybody then rules out each state in which the speaker would have said another number. When one
announcement from each in a row rules out nothing, both numbers are common knowledge, so by Aumann (1976) they are equal.

``IDEAL_JS`` is the same thing for the page; the tests run both and compare every step.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Hashable, Sequence

__all__ = ["World", "dialogue", "pooled", "common_knowledge", "TOYS", "IDEAL_JS"]


@dataclass(frozen=True)
class World:
    weights: dict           # state -> whole number > 0
    a: tuple                # partition of the first speaker: a tuple of frozensets
    b: tuple
    event: frozenset

    def __post_init__(self):
        states = set(self.weights)
        if not states or any(int(w) != w or w <= 0 for w in self.weights.values()):
            raise ValueError("every state needs a whole-number weight above 0")
        for part in (self.a, self.b):
            flat = [s for c in part for s in c]
            if len(flat) != len(set(flat)) or set(flat) != states or any(not c for c in part):
                raise ValueError("a partition must hold every state exactly once")
        if not set(self.event) <= states:
            raise ValueError("the event names a state that does not exist")


def world(weights, a, b, event) -> World:
    return World(dict(weights), tuple(frozenset(c) for c in a), tuple(frozenset(c) for c in b), frozenset(event))


def cell(part: Sequence[frozenset], s: Hashable) -> frozenset:
    return next(c for c in part if s in c)


def chance(w: World, given) -> Fraction:
    return Fraction(sum(w.weights[s] for s in given if s in w.event), sum(w.weights[s] for s in given))


def pooled(w: World, true) -> Fraction:
    """What both would say with all information on the table."""
    return chance(w, cell(w.a, true) & cell(w.b, true))


def common_knowledge(w: World, true) -> frozenset:
    """The cell of the meet (finest common coarsening) that holds the true state."""
    got = {true}
    while True:
        new = {s for t in got for part in (w.a, w.b) for s in cell(part, t)}
        if new == got:
            return frozenset(got)
        got = new


def dialogue(w: World, true) -> list:
    """The announcements: [{"who", "says", "public" (states still possible afterwards), "ruled_out"}]. The last one from each is their agreed number."""
    if true not in w.weights:
        raise ValueError("the true state does not exist")
    public, out, quiet, who = frozenset(w.weights), [], 0, 0
    while quiet < 2:
        part = (w.a, w.b)[who]
        says = chance(w, cell(part, true) & public)
        kept = frozenset(s for s in public if chance(w, cell(part, s) & public) == says)
        out.append({"who": "AB"[who], "says": says, "public": kept, "ruled_out": public - kept})
        quiet = quiet + 1 if kept == public else 0
        public, who = kept, 1 - who
    if len(out) == 1:  # cannot happen: two quiet announcements are needed
        raise AssertionError
    return out


_HINT = {"Yaa": 4, "Yab": 2, "Yba": 2, "Ybb": 1, "Naa": 1, "Nab": 2, "Nba": 2, "Nbb": 4}
TOYS = {
    "aumann": {"world": world({s: 1 for s in "abcd"}, ["ab", "cd"], ["abc", "d"], "ad"), "true": "a"},
    "nine": {"world": world({s: 1 for s in range(1, 10)}, [{1, 2, 3}, {4, 5, 6}, {7, 8, 9}], [{1, 2, 3, 4}, {5, 6, 7, 8}, {9}], {3, 4}), "true": 1},
    "repeat": {"world": world({s: 1 for s in range(1, 10)}, [{1, 2, 3}, {4, 5, 6}, {7, 8, 9}], [{1, 2, 3, 4}, {5, 6, 7, 8}, {9}], {1, 5, 9}), "true": 1},
    "coins": {"world": world({s: 1 for s in range(1, 5)}, [{1, 2}, {3, 4}], [{1, 3}, {2, 4}], {1, 4}), "true": 1},
    # the first letter is the answer (Yes/No), then what A's and B's hint say; a hint is right two times in three
    "hints": {"world": world(_HINT, [{s for s in _HINT if s[1] == x} for x in "ab"], [{s for s in _HINT if s[2] == x} for x in "ab"], {s for s in _HINT if s[0] == "Y"}),
              "true": "Yaa"},
}

IDEAL_JS = r"""
// states: [{id, w, a, b, e}] = weight, A's cell, B's cell, in the event. Exact: whole numbers only.
const Ideal={
 gcd(x,y){while(y){[x,y]=[y,x%y]}return x},
 chance(S){let y=0,t=0;for(const s of S){t+=s.w;if(s.e)y+=s.w}const g=Ideal.gcd(y,t)||1;return [y/g,t/g]},
 dialogue(states,trueId){const T=states.find(s=>s.id===trueId);let K=states.slice(),out=[],quiet=0,who=0;
  while(quiet<2){const k=who?'b':'a',say=c=>Ideal.chance(K.filter(s=>s[k]===c)),q=say(T[k]);
   const kept=K.filter(s=>{const p=say(s[k]);return p[0]===q[0]&&p[1]===q[1]});
   out.push({who:'AB'[who],says:q,public:kept.map(s=>s.id),ruledOut:K.filter(s=>!kept.includes(s)).map(s=>s.id)});
   quiet=kept.length===K.length?quiet+1:0;K=kept;who=1-who}
  return out},
 pooled(states,trueId){const T=states.find(s=>s.id===trueId);return Ideal.chance(states.filter(s=>s.a===T.a&&s.b===T.b))}
};
"""


def js_states(w: World) -> list:
    """The world in the page's form."""
    return [{"id": s, "w": n, "a": next(i for i, c in enumerate(w.a) if s in c), "b": next(i for i, c in enumerate(w.b) if s in c), "e": s in w.event}
            for s, n in w.weights.items()]
