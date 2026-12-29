"""The arithmetic of ``what_if.html``: scenarios on one forecast, and exact updates on a small network of questions.

Part 1. A forecast is (kind, parts), a part a start and named steps in log-odds, as in ``harness/explain.py``. A scenario is a list
of changes (``scenarios.json``): ``settle`` a part (it is now known, so all evidence about it stops counting), ``keep`` a share of a
step (0 when the scenario makes the step's fact untrue or says the same thing), ``push`` a part by a strength, ``restart`` a part from
a new chance. ``apply`` combines the scenarios that are on, or refuses with a reason.

Part 2. A network of yes/no nodes with two layers: roots, which are independent, and children, each with one or two roots as parents.
A link states P(child if parent yes) and P(child if parent no). ``build_net`` refuses a link that does not give back the child's own
number (law of total probability); ``posterior`` sums the whole joint table, so it is exact.

``WHATIF_JS`` is the same arithmetic for the page; tests/method/test_whatif.py runs both and compares them.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Optional

from ..arithmetic import expit, logit
from ..harness.explain import ARITH_JS, part_p

__all__ = ["STOPS", "CHANCES", "DataError", "LinkError", "load", "check_scenarios", "apply", "limit", "build_net", "solve_link",
           "cells", "posterior", "WHATIF_JS", "extract"]

HERE = Path(__file__).resolve().parent
STOPS = (-1.5, -0.9, -0.4, -0.15, 0.0, 0.15, 0.4, 0.9, 1.5)
STOP_WORDS = ("very strongly towards No", "strongly towards No", "somewhat towards No", "slightly towards No", "neither way",
              "slightly towards Yes", "somewhat towards Yes", "strongly towards Yes", "very strongly towards Yes")
CHANCES = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99)
STATED_WITHIN = 0.0051     # a link's stated numbers are rounded; they must give back the headline to half a point
IMPOSSIBLE = 1e-12
FORECASTS = ("darwin-port", "albanese-next-pm", "aukus-first-submarine-rotation", "li-qiang-standing-committee", "china-trade-measure-australia")


class DataError(ValueError):
    """A scenario or link file that says something the reports or the arithmetic do not allow."""


class LinkError(DataError):
    """A link whose two chances contradict the two headline numbers."""


# ------------------------------------------------------------------ data
def extract(folder: Path, names=FORECASTS) -> dict:
    """The numbers and words this page needs, from finished report folders (read only)."""
    from ..harness.explain import build_view
    rd = lambda p: json.loads(p.read_text(encoding="utf-8"))  # noqa: E731
    out = {}
    for n in names:
        d = Path(folder) / n
        v = build_view(rd(d / "record.json"), rd(d / "result.json"), rd(d / "pack.json"), judgement=rd(d / "judgement.json"),
                       story=rd(d / "story.json") if (d / "story.json").is_file() else None)
        out[n] = {"question": {k: v["question"][k] for k in ("text", "yes_if", "deadline", "edge_cases")}, "as_of": v["as_of"], "made_at": v["made_at"],
                  "kind": v["structure"]["kind"], "q": v["q"], "because": v["answer"]["because"],
                  "parts": [{"id": p["id"], "name": p["name"], "question": p["question"], "start": p["start"]["p"], "start_says": p["start"]["sentence"], "p": p["p"],
                             "steps": [{k: s[k] for k in ("id", "name", "learned", "log_lr")} for s in p["steps"]]} for p in v["parts"]]}
    return out


def load(name: str) -> dict:
    return json.loads((HERE / f"{name}.json").read_text(encoding="utf-8"))


def _texts(f: dict) -> list:
    return [("The question says", f["question"]["yes_if"])] + [("The question says", t) for t in f["question"]["edge_cases"]] + \
        [("The first step asks" if k == 0 else "The next step asks", p["question"]) for k, p in enumerate(f["parts"])]


def rule_from(f: dict, rule: str) -> Optional[str]:
    return next((who for who, t in _texts(f) if rule in t), None)


def check_scenarios(forecasts: dict, data: dict) -> None:
    for q in data["questions"]:
        f = forecasts[q["id"]]
        if f["kind"] not in ("single", "chain"):
            raise DataError(f"{q['id']}: only single questions and chains are handled")
        steps, parts = {s["id"] for p in f["parts"] for s in p["steps"]}, {p["id"] for p in f["parts"]}
        ids = [s["id"] for s in q["scenarios"]]
        if len(set(ids)) != len(ids) or not 2 <= len(ids) <= 4:
            raise DataError(f"{q['id']}: 2 to 4 scenarios with different names")
        for s in q["scenarios"]:
            at, ops = f"{q['id']}/{s['id']}", [c["op"] for c in s["changes"]]
            bad = {c["part"] for c in s["changes"] if "part" in c} - parts | \
                {x for c in s["changes"] for x in [c.get("step"), *c.get("drops", [])] if x} - steps
            if bad:
                raise DataError(f"{at}: the report has no {sorted(bad)}")
            if s["kind"] == "logic":
                if set(ops) != {"settle"}:
                    raise DataError(f"{at}: a scenario that follows from the question may only settle a part")
                if not s.get("rule") or not rule_from(f, s["rule"]):
                    raise DataError(f"{at}: its rule must be quoted word for word from the question")
            elif s["kind"] == "assumption":
                dials = [c for c in s["changes"] if c["op"] in ("push", "restart")]
                if len(dials) != 1 or set(ops) - {"push", "restart", "keep"}:
                    raise DataError(f"{at}: an assumption has exactly one number that the reader can change")
                if dials[0]["op"] == "push" and dials[0]["strength"] not in STOPS or dials[0]["op"] == "restart" and dials[0]["p"] not in CHANCES:
                    raise DataError(f"{at}: its number must be one the reader can pick")
                if any(not 0 <= c["keep"] < 1 for c in s["changes"] if c["op"] == "keep"):
                    raise DataError(f"{at}: keep is a share below 1")
                if not all(c.get("why") for c in s["changes"]):
                    raise DataError(f"{at}: every change needs a reason")
            else:
                raise DataError(f"{at}: kind is logic or assumption")
            for k in ("not_with", "once_with"):
                for o in s.get(k, []):
                    if o["id"] not in ids or o["id"] == s["id"] or not o.get("why"):
                        raise DataError(f"{at}: {k} names another scenario of the question and a reason")


# ------------------------------------------------------------------ part 1: scenarios
def dial(s: dict) -> Optional[dict]:
    return next((c for c in s["changes"] if c["op"] in ("push", "restart")), None)


def _value(s: dict, c: dict, dials: dict) -> float:
    return float(dials.get(s["id"], c["strength"] if c["op"] == "push" else c["p"]))


def refusal(on: list) -> Optional[dict]:
    """Why two of the scenarios cannot be on together, or None. On: scenarios in the file's order."""
    for a, b in itertools.combinations(on, 2):
        for x, y in ((a, b), (b, a)):
            for o in x.get("not_with", []):
                if o["id"] == y["id"]:
                    return {"a": a["id"], "b": b["id"], "why": o["why"]}
        for c in a["changes"]:
            for d in b["changes"]:
                if c.get("part") != d.get("part") or c["op"] != d["op"]:
                    continue
                if c["op"] == "settle" and c["to"] != d["to"]:
                    return {"a": a["id"], "b": b["id"], "why": "One says that this step happens, the other that it does not."}
                if c["op"] == "restart":
                    return {"a": a["id"], "b": b["id"], "why": "Each replaces the starting point of the same step, and there can be only one."}
    return None


def whole(f: dict, st: dict) -> float:
    """The forecast in a state: {"known": {part: bool}, "start": {part: p}, "keep": {step: share}, "push": {part: [x, ...]}}."""
    out = 1.0
    for p in f["parts"]:
        if p["id"] in st["known"]:
            if not st["known"][p["id"]]:
                return 0.0
            continue
        xs = [s["log_lr"] * st["keep"].get(s["id"], 1.0) for s in p["steps"]] + st["push"].get(p["id"], [])
        out *= part_p(logit(st["start"].get(p["id"], p["start"])), xs)
    return out


def apply(f: dict, scenarios: list, on: set, dials: Optional[dict] = None) -> dict:
    """The forecast with the scenarios in ``on``. dials: {scenario id: strength or chance chosen by the reader}.

    {"refused": {...}} or {"q", "trail": [{"op", "scenario", "step", "why", "from", "to"}, ...], "moot": [scenario ids that no longer
    matter], "once": [[scenario left out, reason]], "state"}. The trail starts at the report's number and ends at q."""
    dials, act = dials or {}, [s for s in scenarios if s["id"] in on]
    no = refusal(act)
    if no:
        return {"refused": no}
    st = {"known": {}, "start": {}, "keep": {}, "push": {}}
    part_of = {s["id"]: p["id"] for p in f["parts"] for s in p["steps"]}
    order = {p["id"]: k for k, p in enumerate(f["parts"])}
    trail, moot, once, cur = [], [], [], whole(f, st)

    def note(s, c, **more):
        nonlocal cur
        new = whole(f, st)
        trail.append({"op": c["op"], "scenario": s["id"], "step": c.get("step"), "why": c.get("why"), "from": cur, "to": new, **more})
        cur = new

    for s in act:
        for c in s["changes"]:
            if c["op"] == "settle" and c["part"] not in st["known"]:
                st["known"][c["part"]] = c["to"]
                note(s, c)
    failed = min([order[p] for p, yes in st["known"].items() if not yes], default=None)
    gone = lambda part: part in st["known"] or failed is not None  # noqa: E731

    # the same news told twice: per part only the stronger push counts
    dropped = set()
    for a, b in itertools.combinations(act, 2):
        why = next((o["why"] for x, y in ((a, b), (b, a)) for o in x.get("once_with", []) if o["id"] == y["id"]), None)
        ca, cb = dial(a), dial(b)
        if why and ca["op"] == cb["op"] == "push" and ca["part"] == cb["part"] and not gone(ca["part"]):
            weaker = a if abs(_value(a, ca, dials)) < abs(_value(b, cb, dials)) else b
            if weaker["id"] not in dropped:
                dropped.add(weaker["id"])
                once.append([weaker["id"], why])

    for s in act:
        d = dial(s)
        if d and gone(d["part"]) and all(gone(part_of[c["step"]]) for c in s["changes"] if c["op"] == "keep"):
            moot.append(s["id"])
    for op in ("restart", "keep", "push"):
        for s in act:
            for c in s["changes"]:
                if c["op"] != op or gone(c.get("part") or part_of[c["step"]]):
                    continue
                if op == "restart":
                    st["start"][c["part"]] = _value(s, c, dials)
                    st["keep"].update({x: 0.0 for x in c.get("drops", [])})
                elif op == "keep":
                    if c["keep"] >= st["keep"].get(c["step"], 1.0):
                        continue  # another scenario already took out at least as much of this step
                    st["keep"][c["step"]] = float(c["keep"])
                elif s["id"] in dropped:
                    continue
                else:
                    st["push"].setdefault(c["part"], []).append(_value(s, c, dials))
                note(s, c)
    return {"q": cur, "trail": trail, "moot": moot, "once": once, "state": st}


def limit(q: float, x: float) -> Optional[float]:
    """The largest chance S can have if P(Q) = q and P(Q if S) = x are both right (then P(Q if not S) reaches 0 or 1)."""
    if abs(x - q) < 1e-9:
        return None
    return q / x if x > q else (1.0 - q) / (1.0 - x)


# ------------------------------------------------------------------ part 2: the map
def solve_link(a: float, b: float, if_yes: float) -> float:
    """P(B if not A) from P(A) = a, P(B) = b and P(B if A). Refuses numbers that cannot all be true."""
    no = (b - a * if_yes) / (1.0 - a)
    if not -1e-9 <= no <= 1.0 + 1e-9:
        raise LinkError("These numbers cannot all be right at once.")
    return min(max(no, 0.0), 1.0)


def cells(a: float, b: float, c: float, xa: float, xb: float, shift: float) -> list:
    """P(C | A, B) as [neither, only A, only B, both] for independent A and B, from P(C) = c, P(C if A) = xa and P(C if B) = xb.

    Both together: the two pushes add up in log-odds, plus ``shift`` where they rest on the same evidence. The other three cells
    then follow from the law of total probability, so all three headline numbers stay exact."""
    both = expit(logit(xa) + logit(xb) - logit(c) + shift)
    only_a = (xa - b * both) / (1.0 - b)
    only_b = (xb - a * both) / (1.0 - a)
    none = (c - a * xa - (1.0 - a) * b * only_b) / ((1.0 - a) * (1.0 - b))
    out = [none, only_a, only_b, both]
    if any(not -1e-9 <= v <= 1.0 + 1e-9 for v in out):
        raise LinkError("These numbers cannot all be right at once.")
    return [min(max(v, 0.0), 1.0) for v in out]


def build_net(forecasts: dict, scenarios: dict, data: dict) -> dict:
    """{"ids", "p": [...], "links": [{"from", "to", "yes", "no", ...}], "shift": {child: x}}; raises LinkError on any contradiction."""
    ids = [n["id"] for n in data["nodes"]]
    p = {n["id"]: forecasts[n["forecast"]]["q"] if "forecast" in n else float(n["p"]) for n in data["nodes"]}
    by_q = {q["id"]: q["scenarios"] for q in scenarios["questions"]}
    parents: dict = {}
    links = []
    for k in data["links"]:
        a, b, at = k["from"], k["to"], f"{k['from']} -> {k['to']}"
        if not k.get("reason"):
            raise LinkError(f"{at}: no reason, no link")
        total = p[a] * k["if_yes"] + (1 - p[a]) * k["if_no"]
        if abs(total - p[b]) > STATED_WITHIN:
            raise LinkError(f"{at}: {k['if_yes']:.0%} and {k['if_no']:.0%} give {total:.1%}, but the forecast says {p[b]:.1%}")
        if k["kind"] == "logic":      # one side is a rule of the question: exactly 0
            if k["if_no"] != 0 or not k.get("clash"):
                raise LinkError(f"{at}: a link that follows from the question says 'no, if the other is no' and why")
            yes, no = p[b] / p[a], 0.0
            if yes > 1:
                raise LinkError(f"{at}: {b} cannot be likelier than {a}, which it needs")
        else:
            q, sid = k["scenario"]
            yes = apply(forecasts[q], by_q[q], {sid})["q"]
            no = solve_link(p[a], p[b], yes)
        if abs(yes - k["if_yes"]) > STATED_WITHIN or abs(no - k["if_no"]) > STATED_WITHIN:
            raise LinkError(f"{at}: stated {k['if_yes']}, {k['if_no']}; the arithmetic gives {yes:.4f}, {no:.4f}")
        links.append({"from": a, "to": b, "yes": yes, "no": no, "fixed": k["kind"] == "logic"})
        parents.setdefault(b, []).append(k)
    if set(parents) & {k["from"] for k in data["links"]}:
        raise LinkError("a node is a child or a parent, not both")
    shift = {}
    for b, ks in parents.items():
        if len(ks) > 2 or len(ks) == 2 and any(k["kind"] == "logic" for k in ks):
            raise LinkError(f"{b}: at most two causes, both of them assumptions")
        if len(ks) == 2:            # both events together: what the scenarios of Part 1 say when both are on
            (q, s1), (_, s2) = ks[0]["scenario"], ks[1]["scenario"]
            both = apply(forecasts[q], by_q[q], {s1, s2})["q"]
            y1, y2 = (next(x["yes"] for x in links if x["from"] == k["from"] and x["to"] == b) for k in ks)
            shift[b] = logit(both) - (logit(y1) + logit(y2) - logit(p[b]))
    net = {"ids": ids, "p": [p[i] for i in ids], "links": links, "shift": shift}
    posterior(net, {})
    return net


def _tables(net: dict) -> list:
    """Per node (parents as indices, chances by parent values): a root has one chance."""
    at = {n: k for k, n in enumerate(net["ids"])}
    out = [([], [p]) for p in net["p"]]
    for n, k in at.items():
        ks = [x for x in net["links"] if x["to"] == n]
        if len(ks) == 1:
            out[k] = ([at[ks[0]["from"]]], [ks[0]["no"], ks[0]["yes"]])
        elif len(ks) == 2:
            i, j = (at[x["from"]] for x in ks)
            out[k] = ([i, j], cells(net["p"][i], net["p"][j], net["p"][k], ks[0]["yes"], ks[1]["yes"], net["shift"][n]))
    return out


def posterior(net: dict, known: dict) -> Optional[list]:
    """P(node | known) for every node, by adding up the whole joint table; None when the known answers contradict each other."""
    tabs, n = _tables(net), len(net["ids"])
    fixed = [known.get(i) for i in net["ids"]]
    total, acc = 0.0, [0.0] * n
    for m in range(1 << n):
        w = 1.0
        for k in range(n):
            v = m >> k & 1
            if fixed[k] is not None and bool(v) != fixed[k]:
                w = 0.0
                break
            par, t = tabs[k]
            c = t[sum((m >> i & 1) << b for b, i in enumerate(par))]
            w *= c if v else 1.0 - c
        if w:
            total += w
            for k in range(n):
                if m >> k & 1:
                    acc[k] += w
    if total < IMPOSSIBLE:
        return None
    return [a / total for a in acc]


# ------------------------------------------------------------------ the same for the page
WHATIF_JS = ARITH_JS + r"""
const pairs = v => v.flatMap((a, i) => v.slice(i + 1).map(b => [a, b]));
const dialOf = s => s.changes.find(c => c.op === 'push' || c.op === 'restart') || null;
const valueOf = (s, c, dials) => Number(s.id in dials ? dials[s.id] : c.op === 'push' ? c.strength : c.p);
function refusal(on) {
  for (const [a, b] of pairs(on)) {
    for (const [x, y] of [[a, b], [b, a]]) { for (const o of x.not_with || []) { if (o.id === y.id) { return {a: a.id, b: b.id, why: o.why}; } } }
    for (const c of a.changes) { for (const d of b.changes) {
      if (c.part !== d.part || c.op !== d.op) { continue; }
      if (c.op === 'settle' && c.to !== d.to) { return {a: a.id, b: b.id, why: 'One says that this step happens, the other that it does not.'}; }
      if (c.op === 'restart') { return {a: a.id, b: b.id, why: 'Each replaces the starting point of the same step, and there can be only one.'}; }
    } }
  }
  return null;
}
function whole(f, st) {
  let out = 1.0;
  for (const p of f.parts) {
    if (p.id in st.known) { if (!st.known[p.id]) { return 0.0; } continue; }
    const xs = p.steps.map(s => s.log_lr * (st.keep[s.id] ?? 1.0)).concat(st.push[p.id] || []);
    out *= partP(logit(st.start[p.id] ?? p.start), xs);
  }
  return out;
}
function applyOn(f, scenarios, on, dials) {
  const act = scenarios.filter(s => on.includes(s.id)), no = refusal(act);
  if (no) { return {refused: no}; }
  const st = {known: {}, start: {}, keep: {}, push: {}}, partOf = {}, trail = [], moot = [], once = [];
  f.parts.forEach(p => p.steps.forEach(s => { partOf[s.id] = p.id; }));
  let cur = whole(f, st);
  const note = (s, c) => { const to = whole(f, st); trail.push({op: c.op, scenario: s.id, step: c.step ?? null, why: c.why ?? null, from: cur, to}); cur = to; };
  for (const s of act) { for (const c of s.changes) { if (c.op === 'settle' && !(c.part in st.known)) { st.known[c.part] = c.to; note(s, c); } } }
  const failed = Object.values(st.known).some(v => !v), gone = part => part in st.known || failed, dropped = [];
  for (const [a, b] of pairs(act)) {
    const o = (a.once_with || []).find(o => o.id === b.id) || (b.once_with || []).find(o => o.id === a.id), ca = dialOf(a), cb = dialOf(b);
    if (o && ca.op === 'push' && cb.op === 'push' && ca.part === cb.part && !gone(ca.part)) {
      const w = Math.abs(valueOf(a, ca, dials)) < Math.abs(valueOf(b, cb, dials)) ? a : b;
      if (!dropped.includes(w.id)) { dropped.push(w.id); once.push([w.id, o.why]); }
    }
  }
  for (const s of act) { const d = dialOf(s); if (d && gone(d.part) && s.changes.every(c => c.op !== 'keep' || gone(partOf[c.step]))) { moot.push(s.id); } }
  for (const op of ['restart', 'keep', 'push']) { for (const s of act) { for (const c of s.changes) {
    if (c.op !== op || gone(c.part ?? partOf[c.step])) { continue; }
    if (op === 'restart') { st.start[c.part] = valueOf(s, c, dials); (c.drops || []).forEach(x => { st.keep[x] = 0.0; }); }
    else if (op === 'keep') { if (c.keep >= (st.keep[c.step] ?? 1.0)) { continue; } st.keep[c.step] = c.keep; }
    else if (dropped.includes(s.id)) { continue; }
    else { (st.push[c.part] = st.push[c.part] || []).push(valueOf(s, c, dials)); }
    note(s, c);
  } } }
  return {q: cur, trail, moot, once, state: st};
}
function limitOf(q, x) { return Math.abs(x - q) < 1e-9 ? null : x > q ? q / x : (1.0 - q) / (1.0 - x); }
const bad = v => !(v >= -1e-9 && v <= 1.0 + 1e-9), unit = v => Math.min(Math.max(v, 0.0), 1.0);
function solveLink(a, b, yes) { const no = (b - a * yes) / (1.0 - a); return bad(no) ? null : unit(no); }
function cells(a, b, c, xa, xb, shift) {
  const both = expit(logit(xa) + logit(xb) - logit(c) + shift), onlyA = (xa - b * both) / (1.0 - b), onlyB = (xb - a * both) / (1.0 - a);
  const out = [(c - a * xa - (1.0 - a) * b * onlyB) / ((1.0 - a) * (1.0 - b)), onlyA, onlyB, both];
  return out.some(bad) ? null : out.map(unit);
}
function tables(net) {
  const at = {}; net.ids.forEach((n, k) => { at[n] = k; });
  return net.ids.map((n, k) => {
    const ks = net.links.filter(x => x.to === n);
    if (!ks.length) { return [[], [net.p[k]]]; }
    if (ks.length === 1) { return [[at[ks[0].from]], [ks[0].no, ks[0].yes]]; }
    const i = at[ks[0].from], j = at[ks[1].from];
    return [[i, j], cells(net.p[i], net.p[j], net.p[k], ks[0].yes, ks[1].yes, net.shift[n])];
  });
}
function posterior(net, known) {
  const tabs = tables(net), n = net.ids.length, fixed = net.ids.map(i => known[i]), acc = net.ids.map(() => 0.0); let total = 0.0;
  if (tabs.some(t => t[1] === null)) { return 'contradiction'; }
  for (let m = 0; m < (1 << n); m++) {
    let w = 1.0;
    for (let k = 0; k < n; k++) {
      const v = m >> k & 1;
      if (fixed[k] !== undefined && Boolean(v) !== fixed[k]) { w = 0.0; break; }
      const [par, t] = tabs[k]; let c = 0; par.forEach((i, b) => { c += (m >> i & 1) << b; });
      w *= v ? t[c] : 1.0 - t[c];
    }
    if (w) { total += w; for (let k = 0; k < n; k++) { if (m >> k & 1) { acc[k] += w; } } }
  }
  return total < 1e-12 ? null : acc.map(a => a / total);
}
"""
