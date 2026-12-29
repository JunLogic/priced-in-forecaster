"""harness-v0.4.10: a market that points the other way is never a starting point, and a page says "exactly this" only of the question's own market (second Asia run)."""
from test_harness_v4 import LINK, _ids, _reveal

from implied.method.harness import reason as R


def _choice(if_yes, relation="asks_part"):
    return lambda prompt: {"same_question": [], "same_kind": [], "markets": [{"id": _ids(prompt, "Australian Labor Party")[0], "part": "A", **LINK, "if_yes": if_yes, "relation": relation}]}


def _kinds(if_yes):
    pk, _ = _reveal(choice=_choice(if_yes))
    return next(p for p in pk["parts"] if p["id"] == "A")["start"]["kind"], pk


def test_a_market_that_makes_the_step_less_likely_is_evidence_and_no_start():
    kind, _ = _kinds("more likely")
    assert kind == "market"
    kind, pk = _kinds("less likely")
    assert kind != "market" and pk["market"]["items"]  # it stays in the forecast, as a push


def test_exactly_this_is_said_only_of_the_questions_own_market():
    row = {"ticker": "KXT-1", "event_ticker": "KXT", "title": "Will the truce be extended?", "bid": 0.4, "ask": 0.42, "price": 0.41, "volume_24h": 5000.0, "open_interest": 9000.0, "volume": 9000.0,
           "close_ts": 1_900_000_000, "yes_sub_title": "", "status": "active", "category": "World"}
    assert "It asks exactly this." in R._market_start(row, 1_800_000_000, exact=True)["sentence"]  # only the question's own market
    said = R._market_start(row, 1_800_000_000)["sentence"]
    assert "exactly" not in said and "The AI model chose it as a question close to this step." in said and "chain" not in said
    assert "It does not assume what comes before in the chain." in R._market_start(row, 1_800_000_000, "the first step has happened")["sentence"]


def test_a_needed_market_that_points_the_other_way_sets_no_limit():
    for if_yes, limit in (("more likely", True), ("less likely", False)):
        pk, _ = _reveal(choice=_choice(if_yes, "needed"))
        a = [x for x in pk["market"]["items"] if x["part"] == "A"]
        assert a and (a[0]["relation"] == "needed") is limit
        assert bool([b for b in pk["market"].get("bounds") or [] if b.get("part") == "A"]) is limit
