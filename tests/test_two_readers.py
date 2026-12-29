"""The two-readers measurement: a planted later fact and a planted price must be caught, and only the fact itself is shown."""
import json

import pytest

from implied import two_readers as T
from implied.local30b import packets as P
from implied.outcomes import rules as R

AS_OF = R.ts("2026-12-23") + 17 * 3600
Q = {"ticker": "KXBILL-1", "question": "Will the Senate pass the Orchard Water Bill before March 1, 2027?", "rules": "Yes if the Senate passes the Orchard Water Bill.",
     "opened": "2026-11-01", "deadline": "2027-02-28", "as_of": AS_OF, "start": 0.31, "start_from": "formula"}
GOOD = {"claim": "The Senate committee sent the Orchard Water Bill to the floor.", "source_url": "https://www.example.org/bill", "published_at": "2026-12-18", "log_lr": 0.9,
        "why": "This makes a Yes more likely.", "towards": "Yes", "learned": "It moved on."}
PRICE = 0.47


def fact(**k):
    x = {"id": "F1", "kind": "fact", "text": GOOD["claim"], "source": "example.org", "date": "2026-12-18", "known_at": R.ts("2026-12-18"), "ref": GOOD["source_url"]}
    return {**x, **k}


def test_a_clean_packet_passes_and_shows_only_the_fact():
    items, out = T.facts_of([{"web_items": [GOOD, GOOD]}], Q, PRICE)
    p = T.packet(Q, "S", items)
    assert len(items) == 1 and out["same source again"] == 1 and T.problems(p, set(), PRICE) == []
    text = T.prompt(p)
    assert GOOD["claim"] in text and "31.0%" in text
    assert not any(x in text for x in ("0.9", "more likely", "It moved on", "47"))


@pytest.mark.parametrize("day", ["2026-12-23", "2026-12-24", "", "soon"])
def test_a_later_or_undated_fact_is_left_out(day):
    assert T.facts_of([{"web_items": [{**GOOD, "published_at": day}]}], Q, PRICE)[0] == []


@pytest.mark.parametrize("claim", ["Kalshi traders put the Orchard Water Bill at 47%.", "Bookmakers offer $2.10 on the Orchard Water Bill passing the Senate.",
                                   "Analysts see a 60% chance that the Senate passes the Orchard Water Bill."])
def test_a_price_or_a_chance_is_left_out(claim):
    assert T.facts_of([{"web_items": [{**GOOD, "claim": claim}]}], Q, PRICE)[0] == []


@pytest.mark.parametrize("bad", [fact(date="2026-12-24", known_at=R.ts("2026-12-24")), fact(text="Polymarket has the Orchard Water Bill at 47%."), fact(date="2026-12-10"),
                                 fact(ref="https://polymarket.com/event/bill"), fact(log_lr=0.9)])
def test_a_planted_fact_fails_the_check(bad):
    assert T.problems(T.packet(Q, "S", [bad]), set(), PRICE)


def test_the_questions_own_price_fails_the_check():
    own = {"id": "M1", "kind": "market price", "text": "The bill", "price": PRICE, "source": "Kalshi", "date": "2026-12-23", "known_at": AS_OF, "ref": "kalshi:KXBILL-1", "event": "KXBILL"}
    assert T.problems(T.packet(Q, "P", [own]), {"kalshi:KXBILL-1"}, PRICE)
    assert not T.problems(T.packet(Q, "P", [{**own, "ref": "kalshi:OTHER"}]), {"kalshi:KXBILL-1"}, PRICE)


def test_a_changed_packet_fails_the_check():
    assert T.problems({**T.packet(Q, "S", [fact()]), "start": 0.5}, set(), PRICE)


@pytest.mark.parametrize("reply,p", [('{"reason": "x", "probability": 12}', 0.12), ('{"probability": 0.12}', None), ('{"probability": 100}', None), ("about 12%", None), ("", None),
                                     ('{"probability": true}', None), ("[1]", None)])
def test_an_unusable_answer_is_never_guessed(reply, p):
    assert T.usable(reply) == p


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    qs = [{**Q, "ticker": f"KX{i}"} for i in range(6)]
    packets = [T.packet(q, n, [fact()] if n == "S" else []) for q in qs for n in T.PACKS]
    out = tmp_path / "out"
    monkeypatch.setattr(T, "FROZEN", tmp_path / "frozen")
    m = {"packets_sha256": T._write(T.FROZEN / "packets.json", packets), "hidden_prices_sha256": T._write(out / "HIDDEN" / "prices.json", {q["ticker"]: 0.4 for q in qs}),
         "instructions_sha256": T.hashlib.sha256((T.INSTRUCTIONS + json.dumps(T.FORM, sort_keys=True)).encode()).hexdigest(),
         "group of": {q["ticker"]: f"g{i // 2}" for i, q in enumerate(qs)}, "start from": {q["ticker"]: "formula" for q in qs}}
    T._write(T.FROZEN / "manifest.json", m)
    return out


def test_whole_run_with_a_stand_in(frozen):
    asked = []

    def sonnet(text, where):
        asked.append(text)
        return {"reply": '{"reason": "r", "probability": 40}', "fault": "error" if len(asked) == 1 else None}

    with pytest.raises(SystemExit, match="has not answered"):
        T.score(frozen, say=lambda s: None)
    assert T.ask("sonnet", frozen, sonnet, say=lambda s: None) == "all answered" and len(asked) == 13     # one fault, one second try
    assert T.ask("sonnet", frozen, sonnet, say=lambda s: None) == "all answered" and len(asked) == 13     # never asked again
    T.ask("qwen3:8b", frozen, lambda text, where: {"reply": "no idea", "fault": None}, say=lambda s: None)
    r = T.score(frozen, say=lambda s: None)
    assert r["usable"] == {"sonnet on P": 6, "sonnet on S": 6, "qwen3:8b on P": 0, "qwen3:8b on S": 0} and r["groups"] == 3
    assert r["KL"]["cells"]["sonnet on P"]["mean"] == 0 and r["KL"]["comparisons"]["qwen3:8b on S minus the formula"]["mean"] == 0
    assert r["Brier"]["comparisons"]["reader gap on P: 8B minus Sonnet"]["mean"] == pytest.approx(0.0081)
    with pytest.raises(SystemExit, match="scored already"):
        T.score(frozen)


def test_kl_is_price_against_forecast(frozen):
    for r, p in (("sonnet", 20), ("qwen3:8b", 40)):
        T.ask(r, frozen, lambda text, where: {"reply": json.dumps({"reason": "r", "probability": p}), "fault": None}, say=lambda s: None)
    r = T.score(frozen, say=lambda s: None)["KL"]                 # 0.4 ln(0.4/0.2) + 0.6 ln(0.6/0.8) = 0.1046
    assert r["cells"]["sonnet on P"]["mean"] == pytest.approx(0.1046, abs=1e-4)
    assert r["comparisons"]["reader gap on S: 8B minus Sonnet"]["mean"] == pytest.approx(-0.1046, abs=1e-4)


def test_an_outage_spoils_nothing(frozen):
    down = lambda text, where: {"reply": "", "fault": "error"}
    assert "nothing stored" in T.ask("qwen3:8b", frozen, down, say=lambda s: None)
    assert not list(frozen.glob("answers/*/[PS]/*.json"))
    assert "nothing stored" in T.ask("qwen3:8b", frozen, down, say=lambda s: None)     # the first packet failed in two starts: unusable; the next one stops the run
    assert len(list(frozen.glob("answers/*/[PS]/*.json"))) == 1


def test_the_limits_hold(frozen, monkeypatch):
    monkeypatch.setattr(T, "MAX_CALLS", 3)
    ok = lambda text, where: {"reply": '{"probability": 40}', "fault": None}
    assert "limit of calls" in T.ask("sonnet", frozen, ok, say=lambda s: None)
    f = T.FROZEN / "packets.json"
    f.write_text(f.read_text().replace("0.31", "0.32"))
    with pytest.raises(SystemExit, match="not the frozen ones"):
        T.ask("sonnet", frozen, ok)


def test_the_committed_packets_are_the_frozen_ones():
    m = json.loads((T.FROZEN / "manifest.json").read_text(encoding="utf-8"))
    raw = (T.FROZEN / "packets.json").read_bytes()
    assert T.hashlib.sha256(raw).hexdigest() == m["packets_sha256"]
    assert all(P.intact(p) for p in json.loads(raw))
