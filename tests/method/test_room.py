"""The Aumann Room (docs/method/AUMANN_ROOM.md): the exact theorem toy, the split, what a side may see, the runner, the scores. Stub models only."""

from __future__ import annotations

import json
import random
import re
import shutil
import subprocess
from fractions import Fraction as F

import pytest

from implied.forecaster.world import LeakError
from implied.method.arithmetic import expit, logit
from implied.method.room import ideal as I, page as P, score as SC, talk as T, tasks as K
from implied.method.room.split import split


# ------------------------------------------------------------------ the theorem, exactly
def _says(name):
    t = I.TOYS[name]
    return [d["says"] for d in I.dialogue(t["world"], t["true"])]


def test_examples_printed_in_the_papers():
    # Aumann 1976, p. 1237: 1/2 against 1/3 before anybody speaks
    w = I.TOYS["aumann"]["world"]
    assert I.chance(w, I.cell(w.a, "a")) == F(1, 2) and I.chance(w, I.cell(w.b, "a")) == F(1, 3)
    # Geanakoplos and Polemarchakis 1982 (Cowles 639), p. 5 and 6
    assert _says("nine")[:4] == [F(1, 3), F(1, 2), F(1, 3), F(1, 3)]
    assert _says("repeat")[:6] == [F(1, 3), F(1, 4), F(1, 3), F(1, 4), F(1, 3), F(1, 3)]
    # Proposition 3: they agree on 1/2, and the pooled answer is 1
    t = I.TOYS["coins"]
    assert set(_says("coins")) == {F(1, 2)} and I.pooled(t["world"], 1) == 1 and I.pooled(t["world"], 2) == 0


def _random_world(rng, big=False):
    n = rng.randint(2, 9)
    st = list(range(n))

    def part():
        lab = [rng.randint(0, 3) for _ in st]
        return [{s for s in st if lab[s] == x} for x in sorted(set(lab))]
    return I.world({s: rng.randint(1, 10 ** 6 if big else 3) for s in st}, part(), part(), {s for s in st if rng.random() < 0.5}), rng.choice(st)


def test_they_always_end_equal_and_it_is_common_knowledge():
    rng = random.Random(1)
    for _ in range(600):
        w, true = _random_world(rng)
        d = I.dialogue(w, true)
        assert d[-1]["says"] == d[-2]["says"] and not d[-1]["ruled_out"] and not d[-2]["ruled_out"] and len(d) <= 2 * len(w.weights) + 2
        pub = d[-1]["public"]
        assert true in pub and all(I.chance(w, I.cell(p, s) & pub) == d[-1]["says"] for s in pub for p in (w.a, w.b))  # everybody can see it
        assert all(x["public"] <= y["public"] for y, x in zip(d, d[1:]))


def test_if_the_numbers_are_common_knowledge_they_are_equal():
    """Aumann's theorem itself: on the meet's cell, constant posteriors are equal ones."""
    rng, seen = random.Random(2), 0
    for _ in range(4000):
        w, true = _random_world(rng)
        m = I.common_knowledge(w, true)
        qa, qb = ({I.chance(w, I.cell(p, s)) for s in m} for p in (w.a, w.b))
        if len(qa) == len(qb) == 1:
            seen += 1
            assert qa == qb
    assert seen > 100


def test_with_uneven_weights_they_nearly_always_reach_the_pooled_answer():
    rng, same = random.Random(3), 0
    for _ in range(400):
        w, true = _random_world(rng, big=True)
        same += I.dialogue(w, true)[-1]["says"] == I.pooled(w, true)
    assert same > 340  # an event made of whole states still allows ties at 0 and 1


def test_two_independent_hints_give_the_ideal_pool():
    t = I.TOYS["hints"]
    assert _says("hints")[-1] == I.pooled(t["world"], t["true"]) == F(4, 5)
    assert SC.numbers(0.5, 2 / 3, 2 / 3)["pool"] == pytest.approx(0.8)


@pytest.mark.skipif(not shutil.which("node"), reason="no node")
def test_the_page_computes_the_same_dialogue():
    rng, cases = random.Random(4), [(t["world"], t["true"]) for t in I.TOYS.values()]
    cases += [_random_world(rng) for _ in range(150)]
    js = I.IDEAL_JS + "\nconst C=" + json.dumps([[I.js_states(w), s] for w, s in cases]) + ";console.log(JSON.stringify(C.map(([s,t])=>[Ideal.dialogue(s,t),Ideal.pooled(s,t)])))"
    got = json.loads(subprocess.run(["node", "-"], input=js, capture_output=True, text=True, encoding="utf-8", check=True).stdout)
    for (w, s), (d, p) in zip(cases, got):
        mine = I.dialogue(w, s)
        assert [(x["who"], F(*x["says"]), set(x["ruledOut"])) for x in d] == [(x["who"], x["says"], set(x["ruled_out"])) for x in mine]
        assert F(*p) == I.pooled(w, s)


# ------------------------------------------------------------------ questions and halves
def _item(i, kind="news", **kw):
    return {"id": i, "kind": kind, "claim": f"claim {i}", "source": "example.org", "date": "2026-12-01", "keys": [f"id:{i}"], "url": f"https://e.org/{i}", "name": i, **kw}


def _task(qid="q1", p0=0.3, items=None):
    items = items or [_item("m1", "market"), _item("n1"), _item("n2"), _item("w1")]
    return {"id": qid, "cluster": qid, "question": f"Will it happen ({qid})?", "yes_if": "It happens.", "deadline": "2027-06-30", "as_of": "2026-12-22T17:30:06Z",
            "start": {"p": p0, "why": ["Things like this happen 3 times in 10."], "kind": "single"}, "items": items, "halves": split(qid, items)}


def test_split_is_fixed_even_and_keeps_one_fact_on_one_side():
    items = [_item("m1", "market", keys=["event:E"]), _item("m2", "market", keys=["event:E"]), _item("m3", "market"), _item("n1", keys=["id:n1", "id:w1"]), _item("w1"), _item("n2")]
    for i in range(40):
        s = split(f"q{i}", items)
        assert s == split(f"q{i}", items) and sorted(s["A"] + s["B"]) == sorted(x["id"] for x in items)
        for pair in ({"m1", "m2"}, {"n1", "w1"}):
            assert pair <= set(s["A"]) or pair <= set(s["B"])
        assert s["A"] and s["B"] and abs(len(s["A"]) - len(s["B"])) <= 2
    assert len({tuple(split(f"q{i}", items)["A"]) for i in range(40)}) > 3
    assert split("q1", items) == split("q1", [{**x, "claim": "other words", "log_lr": 2.0} for x in items])  # it reads ids, not contents


def _record(tmp_path, evidence, target=None, denied=()):
    d = tmp_path / "some-question"
    d.mkdir()
    rec = {"as_of": "2026-12-22T17:30:06Z", "q": 0.123456, "question": {"text": "Will it?", "resolution_criteria": "It does.", "deadline": "2027-01-31", "event_ticker": None}, "evidence": evidence,
           "decomposition": {"formula": "product", "sub_questions": [{"id": "A", "name": "one", "start": {"p": 0.5, "sentence": "Half."}}, {"id": "B", "name": "two", "start": {"p": 0.4, "sentence": "Two in five."}}]}}
    (d / "record.json").write_text(json.dumps(rec), encoding="utf-8")
    (d / "pack.json").write_text(json.dumps({"denied": {"tickers": list(denied)}, "market": {"items": []}, "_target": target}), encoding="utf-8")
    (d / "judgement.json").write_text(json.dumps({"items": [{"id": "n2", "same_fact_as": "n1"}]}), encoding="utf-8")
    return d


def _ev(i, on=True, **kw):
    return {"id": i, "claim": f"claim {i}", "source_url": f"https://e.org/{i}", "published_at": "2026-12-01", "log_lr": 0.77, "enabled": on, "kind": "news", "why": "SECRET OPINION", "reason": "SECRET OPINION",
            "source_label": "e.org", "name": i, "note": None, **kw}


def test_a_record_becomes_a_question_without_opinions_or_the_price(tmp_path):
    d = _record(tmp_path, [_ev("n1"), _ev("n2", False), _ev("n3", False), _ev("m1", kind="market")], target={"price": 0.4321, "ticker": "KXT-1"}, denied=["KXT-1"])
    task, hidden, why = K.from_folder(d)
    assert not why and hidden == {"price": 0.4321, "ticker": "KXT-1"} and task["start"]["p"] == pytest.approx(0.2)
    assert [x["id"] for x in task["items"]] == ["n1", "m1", "n3"]  # n2 repeats n1; n3 fills up
    K.write_tasks(tmp_path / "out", [task], {task["id"]: hidden})
    text = (tmp_path / "out" / "tasks.json").read_text(encoding="utf-8")
    assert not any(x in text for x in ("0.4321", "KXT-1", "SECRET OPINION", "0.77", "0.123456"))


def test_the_questions_own_market_in_the_evidence_is_refused(tmp_path):
    d = _record(tmp_path, [_ev("n1"), _ev("n3"), _ev("m1", kind="market", source_url="https://x/KXT-1")], denied=["KXT-1"])
    with pytest.raises(LeakError):
        K.from_folder(d)


# ------------------------------------------------------------------ reading an answer
def test_reading():
    ok = lambda s: T.read_answer(s)[0]  # noqa: E731
    assert ok('{"working":"x","percent":12.34,"reason":"The U.S. vote is late. More text."}') == {"percent": 12.3, "reason": "The U.S. vote is late.", "working": "x"}
    assert ok('```json\n{"percent":"40%","reason":"a"}\n```')["percent"] == 40
    for bad in ("", "no", '{"percent":0.12,"reason":"a"}', '{"percent":100}', '{"percent":true}', '{"percent":"many"}', "[1]", '{"reason":"a"}', '{"percent":NaN}'):
        assert T.read_answer(bad)[0] is None and T.read_answer(bad)[1]
    assert len(ok(json.dumps({"percent": 5, "reason": "word " * 200}))["reason"].split()) <= 46


# ------------------------------------------------------------------ the runner, with stub models
class Stub:
    """A model that reads its own prompt like a forecaster would. ``rule(p0, own, other, first)`` -> percent."""
    def __init__(self, name, rule, workers=2, first=None, reason="because of my half"):
        self.name, self.rule, self.workers, self.first, self.reason, self.seen, self.stop_after = name, rule, workers, first or {}, reason, [], None

    def ask(self, text, tag, run_dir):
        if self.stop_after is not None and len(self.seen) >= self.stop_after:
            raise T.Stop("enough")
        self.seen.append((tag, text))
        qid = re.search(r"\((q\w+)\)\?", text).group(1)
        own = [float(x) for x in re.findall(r"Round \d+\. You: ([\d.]+)%", text)]
        other = [float(x) for x in re.findall(r"Round \d+\. The other forecaster: ([\d.]+)%", text)]
        p0 = float(re.search(r"STARTING POINT.*?: ([\d.]+)%", text).group(1))
        x = self.first[qid] if "FIRST ANSWER" not in text and not own else (self.rule(p0, own, other) if own else self.first[qid])
        return {"reply": json.dumps({"working": "w", "percent": round(min(99, max(1, x)), 1), "reason": self.reason}), "status": "ok"}


def adds(p0, own, other):
    return 100 * expit(logit(own[0] / 100) + logit(other[0] / 100) - logit(p0 / 100))


def splits(p0, own, other):
    return 100 * expit((logit(own[-1] / 100) + logit(other[-1] / 100)) / 2)


def stays(p0, own, other):
    return own[-1]


def yields_(p0, own, other):
    return other[-1]


def _room(tmp_path, ra, rb, n=8, **kw):
    out, rng = tmp_path / "room", random.Random(7)
    ts = [_task(f"q{i}", 0.3) for i in range(n)]
    if not (out / "tasks.json").exists():
        K.write_tasks(out, ts, {t["id"]: {"price": 0.4} for t in ts})
    fa, fb = ({t["id"]: rng.randint(12, 60) for t in ts} for _ in range(2))
    a, b = Stub("a", ra, first=fa), Stub("b", rb, workers=1, first=fb)
    return T.Room(out, a, b, say=lambda *_: None, **kw), a, b, out


@pytest.mark.parametrize("rule,k", [(adds, 1.0), (splits, 0.5)])
def test_the_score_tells_adding_from_splitting(tmp_path, rule, k):
    room, a, b, out = _room(tmp_path, rule, rule)
    res = room.run()
    assert res["stopped"] is None and res["open"] == 0 and res["games"] == {"agreed": 8}
    rep = SC.report(out)
    assert rep["adding_up_k"]["value"] == pytest.approx(k, abs=0.02) and rep["n"] == 8
    assert rep["adding_up_k"]["ci95"][0] == pytest.approx(k, abs=0.03)
    x = rep["rows"][0]["numbers"]
    assert x["agreed"] == pytest.approx(x["pool" if k == 1 else "mid"], abs=0.01)
    assert rep["paired"]["kl"]["agreed - mean"]["n"] == 8 and set(rep["pull"]) >= {"real", "mute", "fake", "dice"}
    assert rep["pull"]["dice"]["value"] == pytest.approx(0, abs=0.02)  # the stub keeps its number for the dice and alone


def test_a_second_throw_of_the_dice_is_not_mistaken_for_listening(tmp_path):
    """Models that ignore everybody and draw a new number each time: the pull towards the partner is noise, and the net effect shows it."""
    class Noisy(Stub):
        def ask(self, text, tag, run_dir):
            x = 100 * expit(random.Random(text + tag).gauss(logit(0.3), 0.8))  # the same draw in any order of the threads
            return {"reply": json.dumps({"working": "", "percent": round(min(99, max(1, x)), 1), "reason": "r"}), "status": "ok"}
    out, ts = tmp_path / "room", [_task(f"q{i}", 0.3) for i in range(80)]
    K.write_tasks(out, ts, {})
    T.Room(out, Noisy("a", None, workers=1), Noisy("b", None, workers=1), max_rounds=1, a_controls=80, say=lambda *_: None).run()
    rep = SC.report(out, 1)
    assert rep["pull"]["real"]["value"] > 0.25 and rep["pull"]["alone"]["value"] > 0.25  # it looks like giving in ...
    for k in ("real - alone", "real - again", "a_real - a_alone"):
        lo, hi = rep["net"][k]["ci95"]
        assert lo < 0 < hi and abs(rep["net"][k]["value"]) < 0.25  # ... and is none
    assert rep["noise"]["B"]["again_sd"]["value"] > 0.4


def test_giving_in_is_seen(tmp_path):
    room, *_, out = _room(tmp_path, stays, yields_)
    assert room.run()["games"] == {"agreed": 8}
    rep = SC.report(out)
    assert rep["a_travelled"]["value"] == pytest.approx(0, abs=0.01) and rep["b_travelled"]["value"] == pytest.approx(1, abs=0.01)
    assert rep["pull"]["fake"]["value"] == pytest.approx(1, abs=0.01)


def test_nobody_moves_or_time_runs_out(tmp_path):
    room, *_, out = _room(tmp_path / "x", stays, stays, n=3)
    room.run()
    g = [T.game_state(out / "games" / t["id"]) for t in room.tasks]
    assert {(x["end"], len(x["rounds"])) for x in g} <= {("stuck", 2), ("agreed", 2)} and any(x["end"] == "stuck" for x in g)
    away = lambda p0, own, other: own[-1] + (1 if own[-1] >= other[-1] else -1)  # noqa: E731
    room, *_, out = _room(tmp_path / "y", away, away, n=3)
    assert "time" in room.run()["games"]
    assert max(len(T.game_state(out / "games" / t["id"])["rounds"]) for t in room.tasks) == 5


def test_a_side_never_sees_the_other_half_or_the_price(tmp_path):
    plant = {s: f"PLANTED SENTENCE {s}" for s in "AB"}
    out, t = tmp_path / "room", _task("q1")
    for s in "AB":
        x = next(x for x in t["items"] if x["id"] == t["halves"][s][0])
        x["claim"] = plant[s]
    K.write_tasks(out, [t], {"q1": {"price": 0.4321}})
    a, b = Stub("a", splits, first={"q1": 20}), Stub("b", splits, first={"q1": 60}, workers=1)
    T.Room(out, a, b, a_controls=1, say=lambda *_: None).run()
    assert a.seen and len(b.seen) >= 6
    assert all(plant["A"] in x and plant["B"] not in x for _, x in a.seen) and all(plant["B"] in x and plant["A"] not in x for _, x in b.seen)
    assert not any(w in x for _, x in a.seen + b.seen for w in ("43.2", "0.4321", "Sonnet", "qwen", "Claude", "add up", "compromise", '"w"'))
    assert not any("notes" in x for _, x in a.seen) and all("your notes" in x for _, x in b.seen)  # Sonnet is never asked for its reasoning, only for its answer
    # the only way across: the other side says it aloud
    out2 = tmp_path / "room2"
    K.write_tasks(out2, [t], {})
    a, b = Stub("a", splits, first={"q1": 20}, reason=plant["A"]), Stub("b", splits, first={"q1": 60}, workers=1)
    T.Room(out2, a, b, controls=(), say=lambda *_: None).run()
    assert plant["A"] not in b.seen[0][1] and all(plant["A"] in x for _, x in b.seen[1:])


def test_control_prompts(tmp_path):
    room, a, b, out = _room(tmp_path, splits, splits, n=6, a_controls=2)
    room.run()
    by = {}
    for tag, x in b.seen:
        by.setdefault(tag.split(" ")[2], []).append(x)
    assert all("drew this number at random" in x and "other forecaster" not in x for x in by["c_dice"])
    assert all("other forecaster" not in x and "random" not in x for x in by["c_alone"])
    assert all("(gave no reason)" in x and "random" not in x for x in by["c_fake"] + by["c_mute"])
    assert sum(tag.endswith("ca_alone") for tag, _ in a.seen) == 2
    first = {tag.split(" ")[1]: x for tag, x in b.seen if tag.endswith(" B0")}
    assert all(sorted(by["again1"]) == sorted(first.values()) for by in [{"again1": by["c_again1"]}])  # word for word the first question
    for q in ("q0", "q1", "q2"):
        for own in (1, 3, 20, 50, 97, 99):
            assert abs(logit(T.made_up(q, own) / 100) - logit(own / 100)) > 0.9


def test_unreadable_answers(tmp_path):
    out, t = tmp_path / "room", [_task("q1"), _task("q2")]
    K.write_tasks(out, t, {})

    class Bad(Stub):
        def ask(self, text, tag, run_dir):
            r = super().ask(text, tag, run_dir)
            if " q1 A1" in tag or (" q2 A0" in tag) or (" q1 A0" in tag and "again" not in tag):
                r["reply"] = "I would rather not"
            return r
    a, b = Bad("a", splits, first={"q1": 20, "q2": 20}), Stub("b", splits, first={"q1": 60, "q2": 60}, workers=1)
    res = T.Room(out, a, b, say=lambda *_: None).run()
    assert res["open"] == 0 and res["games"].get("void") == 1
    first, second = (json.loads((out / "games/q1" / f"{n}.json").read_text(encoding="utf-8")) for n in ("A0", "A1"))
    assert len(first["tries"]) == 2 and first["percent"] == 20 and first["tries"][0]["problem"]
    assert second["unreadable"] and second["percent"] == 20 and second["reason"] == ""
    assert not (out / "games/q2/A1.json").exists()
    assert SC.report(out)["n"] == 1 and SC.report(out)["unreadable"] == 1


def test_stop_and_go_on(tmp_path):
    room, a, b, out = _room(tmp_path, splits, splits, n=6)
    a.stop_after = 4
    res = room.run()
    assert res["stopped"] == "enough" and len(a.seen) == 4
    kept = {p: p.read_text(encoding="utf-8") for p in out.glob("games/*/*.json")}
    asked = {x for x, _ in a.seen + b.seen}
    room, a2, b2, _ = _room(tmp_path, splits, splits, n=6)
    assert room.run()["open"] == 0 and not asked & {x for x, _ in a2.seen + b2.seen}
    assert all(p.read_text(encoding="utf-8") == s for p, s in kept.items())
    room, a3, b3, _ = _room(tmp_path, splits, splits, n=6)
    assert room.run()["asked"] == 0 and not a3.seen + b3.seen
    t = json.loads((out / "tasks.json").read_text(encoding="utf-8"))
    t["tasks"][0]["question"] += " (q0)? changed"
    (out / "tasks.json").write_text(json.dumps(t), encoding="utf-8")
    with pytest.raises(SystemExit):  # old answers are never mixed with a changed question
        _room(tmp_path, splits, splits, n=6)[0].run()
    with pytest.raises(SystemExit):
        K.write_tasks(out, [_task("q9")], {})


def test_sonnet_calls_are_counted_before_they_are_made(tmp_path):
    class Judge:
        n = 0

        def run(self, prompt, run_dir, **kw):
            Judge.n += 1
            assert kw["news"] == "none" and kw["schema"] == T.SCHEMA
            return {"status": "limit" if Judge.n == 3 else "ok", "reply": '{"percent":30,"reason":"r","working":""}'}
    s = T.Sonnet(tmp_path / "calls.txt", cap=3, judge=Judge())
    assert s.ask("x", "t1", tmp_path)["reply"] and s.used() == 1
    s.ask("x", "t2", tmp_path)
    with pytest.raises(T.Stop, match="limit"):
        s.ask("x", "t3", tmp_path)
    with pytest.raises(T.Stop, match="cap"):
        s.ask("x", "t4", tmp_path)
    assert Judge.n == 3 and s.used() == 3


def test_a_refusal_stops_the_side_and_is_not_asked_again(tmp_path):
    class Judge:
        n = 0

        def run(self, prompt, run_dir, **kw):
            Judge.n += 1
            return {"status": "error", "reply": "API Error: Sonnet's safeguards flagged this message"}
    out = tmp_path / "room"
    K.write_tasks(out, [_task("q1"), _task("q2"), _task("q3")], {})
    a = T.Sonnet(tmp_path / "c.txt", cap=9, workers=1, judge=Judge())
    res = T.Room(out, a, Stub("b", splits, first={f"q{i}": 40 for i in (1, 2, 3)}, workers=1), say=lambda *_: None).run()
    assert Judge.n == 1 and "safeguards" in res["stopped"] and not list(out.glob("games/*/A0.json")) and len(list(out.glob("games/*/B0.json"))) == 3


def test_arithmetic():
    x = SC.numbers(0.1, 0.2, 0.2, 0.3, 0.3)
    assert x["mean"] == pytest.approx(0.2) and x["mid"] == pytest.approx(0.2) and x["agreed"] == pytest.approx(0.3)
    assert x["pool"] == pytest.approx(0.36) and x["pool"] > 0.2  # both halves push up: further than either (odds 1/4 x 1/4 x 9 = 9/16)
    x = SC.numbers(0.3, 0.2, 0.42)
    assert 0.2 < x["pool"] < 0.42
    assert SC.slope([]) is None and SC.slope([(1, 2), (2, 4)]) == 2
    assert SC.boot([{"cluster": "a"}] * 9, len)["ci95"] is None  # one event: no interval


# ------------------------------------------------------------------ the page
def test_captions_say_who_moved_and_where_to():
    c = P.captions(30, [20, 25, 41], [40, 40, 30.2], "time")
    assert c[0] == "Both start from 30%." and "Sonnet says 20%, Qwen says 40%. They are 20 points apart." in c[1]
    assert "Sonnet went up from 20% to 25%, towards the other. Qwen stayed at 40%. They are 15 points apart." == c[2]
    assert "Sonnet went up from 25% to 41%, past the other’s number" in c[3] and "Qwen went down from 40% to 30.2%, towards the other" in c[3] and "time is up" in c[3]
    assert "away from the other" in P.captions(30, [20, 15], [40, 40], "stuck")[2]
    assert "all the way to the other’s number" in P.captions(30, [20, 40], [40, 40], "agreed")[2]


def _row(p0, a, b, la, lb):
    l0 = logit(p0)
    return {"numbers": SC.numbers(p0, a, b, la, lb), "shift_a": logit(a) - l0, "shift_b": logit(b) - l0, "gap": logit(b) - logit(a), "move_a": logit(la) - logit(a), "move_b": logit(lb) - logit(b)}


def test_the_verdict_on_one_conversation():
    assert P.verdict(_row(0.1, 0.2, 0.2, 0.36, 0.36))["kind"] == "add"
    v = P.verdict(_row(0.1, 0.2, 0.3, 0.25, 0.25))
    assert v["kind"] == "split" and "same way" in v["why"] and v["moved"][0]["share"] == pytest.approx(0.53, abs=0.02)
    v = P.verdict(_row(0.3, 0.2, 0.42, 0.3, 0.3))
    assert v["kind"] == "same" and "opposite" in v["why"]
    assert "beyond" in P.verdict(_row(0.1, 0.2, 0.2, 0.6, 0.6))["text"] and "other side of halfway" in P.verdict(_row(0.1, 0.3, 0.3, 0.2, 0.2))["text"]


def test_the_page_is_one_file_and_its_script_parses(tmp_path):
    room, *_, out = _room(tmp_path, splits, splits, n=6)
    room.run()
    assert P.page_data([out])["groups"][0]["kind"] == "demo"  # single forecasts are never shown as a test, even if one has a price
    t = json.loads((out / "tasks.json").read_text(encoding="utf-8"))
    (out / "tasks.json").write_text(json.dumps({**t, "source": "some-bank"}), encoding="utf-8")
    data = P.build([out], tmp_path / "p.html")
    text = (tmp_path / "p.html").read_text(encoding="utf-8")
    assert data["groups"][0]["kind"] == "test" and len(data["groups"][0]["games"]) == 6 and data["groups"][0]["games"][0]["price"] == 40
    assert data["groups"][0]["games"][0]["again"]["B"] and data["groups"][0]["report"]["net"]["real - alone"]["n"] == 6
    assert not re.search(r'(src|href)="(https?:)?//', text) and "@import" not in text and "url(" not in text and "/*DATA*/" not in text and "{{" not in text
    assert "proves the forecast" not in text and "SMOKE" in text
    if shutil.which("node"):
        js = text.split("<script>")[1].split("</script>")[0]
        (tmp_path / "p.js").write_text(js, encoding="utf-8")
        subprocess.run(["node", "--check", str(tmp_path / "p.js")], check=True)


def test_evidence_must_touch_the_question_and_topics_take_turns():
    q = "Will Neto Bran win the 2027 Guatemalan presidential election?"
    assert not K.touches(q, "Chef Dees' Pumpkin Bran Muffins") and K.touches(q, "Neto Bran leads the polls") and K.touches(q, "Guatemalan elections: a guide")
    assert not K.touches("Will it happen before Jan 1, 2027?", "New year, new rules before Jan 1")
    ts = [{"topic": x, "ticker": i} for i, x in enumerate("ppggpe")]
    assert [t["ticker"] for t in K.in_turn(ts)] == [0, 2, 5, 1, 3, 4]


def test_the_local_model_waits_for_memory(tmp_path):
    class Back:
        def ask_json(self, *a, **k):
            return {"reply": "{}"}
    have = iter([3, 3, 30])
    m = T.Local("x", Back(), free=lambda: next(have))
    m.wait_s = 0
    assert m.ask("q", "t", tmp_path)["status"] == "ok" and m.ask("q", "t", tmp_path)["status"] == "ok"  # loaded: not looked at again
    m = T.Local("x", Back(), free=lambda: 3)
    m.wait_s = 0
    with pytest.raises(T.Stop, match="memory"):
        m.ask("q", "t", tmp_path)
    assert T.free_memory_gb() > 0
