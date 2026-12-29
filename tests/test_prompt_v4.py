"""No-model tests for prompt v4 (EXPLORATORY dev-set work): twin cap, loop stop, shrink, bounds, no look-ahead."""

import math

import numpy as np
import pytest

from implied.context.bounds import Bound, bound_side, combine, make_bound
from implied.context.v4 import (
    OTHER, SAME_FAMILY_OTHER_SUBJECT, ClueContext, Contract, ContextV4, Deadline, MarketContext, PriceHistory,
)
from implied.context.v5 import TEMPLATE_TWIN, TWIN_CAP, cap_twins, classify_twin, entities, prompt_payload
from implied.data.models import to_ts
from implied.forecaster.world import DAY, LeakError, PriceCache, View
from scripts.signal_test import prompt_v4 as pv
from scripts.signal_test import score_prompt_v4 as sp

AS_OF = to_ts("2026-06-15")
D_JUNE = Deadline("2026-06-30", "title", 15, False)
D_DEC = Deadline("2026-12-31", "title", 199, False)
D_LAUNCH = Deadline("2027-12-31", "rules", 564, False)


def clue(mid, title, relation, strength=0.3, price=0.2, deadline=D_DEC):
    return ClueContext(mid, title, deadline, "rules", False, "OTHER", strength, relation, "key", None, None, "",
                       PriceHistory(price, None, None))


def context(target_title, clues):
    target = MarketContext("t", target_title, D_DEC, "Target rules.", False, "OTHER")
    return ContextV4("2026-06-15", target, tuple(clues))


# ------------------------------------------------------------------------------------------- twin cap

def test_twin_cap_keeps_three_template_twins_in_order_and_every_other_clue():
    target = Contract("t", "OpenAI IPO closing market cap above $1.2T?", series="openai-ipo-closing-market-cap-above")
    titles = [
        "Will Anthropic's market cap be between $1.25T and $1.5T at market close on IPO day?",
        "Will Anthropic not IPO by December 31, 2027?",
        "Will Anthropic's market cap be less than $1.25T at market close on IPO day?",
        "Will Anthropic's market cap be between $1.5T and $1.75T at market close on IPO day?",
        "Will Anthropic's market cap be $3.0T or greater at market close on IPO day?",
        "Will Anthropic's market cap be between $2.0T and $2.25T at market close on IPO day?",
    ]
    contracts = {f"c{i}": Contract(f"c{i}", t, series="anthropic-ipo") for i, t in enumerate(titles)}
    ctx = context(target.title, [clue(f"c{i}", t, OTHER) for i, t in enumerate(titles)])
    result = cap_twins(ctx, target, contracts)
    assert result.twins == (0, 2, 3, 4, 5)
    assert result.kept == (0, 1, 2, 3)          # first three twins plus the non-twin, original order
    assert [c.relation for c in result.context.clues] == [TEMPLATE_TWIN, OTHER, TEMPLATE_TWIN, TEMPLATE_TWIN]
    assert sum(c.relation == TEMPLATE_TWIN for c in result.context.clues) == TWIN_CAP


def test_twin_cap_counts_v4_family_twins_and_spares_same_series_and_same_entity_clues():
    target = Contract("t", "Base FDV above $8B one day after launch?", series="base-fdv")
    family = [f"{name} FDV above $2B one day after launch?" for name in ("StandX", "Variational", "Opensea", "Metamask")]
    contracts = {f"f{i}": Contract(f"f{i}", t, series=f"s{i}") for i, t in enumerate(family)}
    contracts["same"] = Contract("same", "Base FDV above $500M one day after launch?", series="base-fdv")
    clues = [clue(f"f{i}", t, SAME_FAMILY_OTHER_SUBJECT) for i, t in enumerate(family)]
    clues.append(clue("same", contracts["same"].title, OTHER))
    result = cap_twins(context(target.title, clues), target, contracts)
    assert result.kept == (0, 1, 2, 4)
    assert classify_twin(target, contracts["same"], OTHER).twin is False


def test_twin_cap_swaps_in_an_entity_matching_twin_when_none_survives():
    target = Contract("t", "Base FDV above $8B one day after launch?", series="base-fdv")
    titles = [f"{name} FDV above $2B one day after launch?" for name in ("StandX", "Variational", "Opensea")]
    titles.append("Base and Metamask FDV above $1B one day after launch?")
    contracts = {f"f{i}": Contract(f"f{i}", t, series=f"s{i}") for i, t in enumerate(titles)}
    clues = [clue(f"f{i}", t, SAME_FAMILY_OTHER_SUBJECT) for i, t in enumerate(titles)]
    result = cap_twins(context(target.title, clues), target, contracts)
    assert result.swapped_in == 3
    assert result.kept == (0, 1, 3)
    assert "base" in entities(target.title)


def test_twin_cap_does_not_touch_contexts_without_twins_and_payload_shows_deadlines():
    target = Contract("t", "Will Gold (GC) hit (HIGH) $5,300 by end of June?", series="gc-hit-jun")
    contracts = {"g": Contract("g", "Will Gold (GC) hit (HIGH) $6,000 by end of December?", series="gc-hit-dec")}
    ctx = context(target.title, [clue("g", contracts["g"].title, OTHER)])
    result = cap_twins(ctx, target, contracts)
    assert result.kept == (0,) and result.dropped == ()
    payload = prompt_payload(result.context, "relevance")
    assert payload["target"]["deadline"] == "2026-12-31" and payload["target"]["days_to_deadline"] == 199
    assert payload["clues"][0]["relevance"] == 0.3 and payload["clues"][0]["relation"] == "different question"
    assert "strength" not in payload["clues"][0]


# ------------------------------------------------------------------------------------------- loop stop

def test_loop_detector_fires_on_a_synthetic_repeating_string():
    detector = pv.LoopDetector()
    assert detector.feed_text("Wait, the clue says 0.32 so the target should be lower than that. " * 20)
    assert detector.fired_at is not None and detector.repeated


def test_loop_detector_needs_three_occurrences_of_a_thirty_token_span():
    span = [f"t{i} " for i in range(30)]
    twice = pv.LoopDetector()
    for token in span * 2:
        twice.add(token)
    assert twice.fired_at is None
    thrice = pv.LoopDetector()
    for token in span * 3:
        thrice.add(token)
    assert thrice.fired_at == 90


def test_loop_detector_ignores_long_non_repeating_text():
    detector = pv.LoopDetector()
    assert not detector.feed_text(" ".join(f"word{i}" for i in range(3000)))


# ------------------------------------------------------------------------------------------- shrink

def logit(p):
    return math.log(p / (1 - p))


def test_confidence_scaled_shrink_matches_the_formula():
    b, q, lam = 0.25, 0.6, 0.5
    for conf, m in (("low", 0.5), ("medium", 1.0), ("high", 1.5)):
        got, factor = pv.confidence_shrink(q, b, lam, conf)
        assert factor == pytest.approx(m * lam)
        assert logit(got) == pytest.approx(logit(b) + m * lam * (logit(q) - logit(b)))


def test_confidence_shrink_never_moves_past_the_model_answer():
    rng = np.random.default_rng(0)
    for _ in range(500):
        b, q, lam = rng.uniform(0.02, 0.98), rng.uniform(0.01, 0.99), rng.uniform(0, 1.5)
        for conf in pv.CONF_MULT:
            got, factor = pv.confidence_shrink(q, b, lam, conf)
            assert min(b, q) - 1e-12 <= got <= max(b, q) + 1e-12
            assert factor <= 1.0
    assert pv.confidence_shrink(0.8, 0.2, 0.9, "high")[0] == pytest.approx(0.8)


def test_reply_validation_is_strict():
    assert pv.validate_reply('{"p": 0.4}', "V4") == (0.4, None)
    assert pv.validate_reply('{"p": 0.4, "confidence": "high"}', "V5") == (0.4, "high")
    for text, variant in (('{"p": 0.4}', "V5"), ('{"p": 0.4, "confidence": "sure"}', "V5"), ('{"p": 1.2}', "V4"),
                          ('{"p": "0.4"}', "V4"), ('{"p": 0.4, "x": 1}', "V4"), ('[0.4]', "V4")):
        with pytest.raises((ValueError, TypeError)):
            pv.validate_reply(text, variant)


def test_task_seeds_are_deterministic_and_differ_by_variant():
    assert pv.task_seed("a", "V1") == pv.task_seed("a", "V1")
    assert pv.task_seed("a", "V1") != pv.task_seed("a", "V2")
    opts = pv.options_for("a", "V4")
    assert opts["temperature"] == 0.6 and opts["top_p"] == 0.95 and opts["top_k"] == 20 and opts["min_p"] == 0
    assert opts["num_predict"] == pv.THINK_CAP + 256 and pv.options_for("a", "V1")["num_predict"] == 4096


# ------------------------------------------------------------------------------------------- bounds

def test_bound_direction_from_threshold_ladders_dates_and_siblings():
    fdv = "This market will resolve to Yes if the FDV is greater than the value 1 day after launch."
    low = Contract("lo", "Predict.fun FDV above $50M one day after launch?", fdv, "pf-fdv")
    high = Contract("hi", "Predict.fun FDV above $1B one day after launch?", fdv, "pf-fdv")
    assert bound_side(low, D_LAUNCH, high, D_LAUNCH) == ("lower", "p")      # harder rung floors the target
    assert bound_side(high, D_LAUNCH, low, D_LAUNCH) == ("upper", "p")      # easier rung caps the target
    june = Contract("j", "Will X happen by June 30, 2026?", "Resolves Yes if X happens by June 30, 2026.")
    dec = Contract("d", "Will X happen by December 31, 2026?", "Resolves Yes if X happens by December 31, 2026.")
    assert bound_side(june, D_JUNE, dec, D_DEC) == ("upper", "p")           # later deadline caps
    assert bound_side(dec, D_DEC, june, D_JUNE) == ("lower", "p")           # earlier deadline floors
    rules = "This market will resolve according to the listed candidate who wins."
    a = Contract("a", "Will Alice win the election?", rules, "race")
    b = Contract("b", "Will Bob win the election?", rules, "race")
    assert bound_side(a, D_DEC, b, D_DEC) == ("upper", "1-p")
    unrelated = Contract("u", "Will it rain in Paris by December 31, 2026?", "Resolves Yes if it rains.")
    assert bound_side(june, D_JUNE, unrelated, D_DEC) is None
    assert make_bound(a, D_DEC, b, D_DEC, 0.7).value == pytest.approx(0.3)


def test_bound_clipping_combines_the_tightest_bounds():
    bounds = combine([Bound("a", "A", "lower", 0.2, 0.2, ""), Bound("b", "B", "lower", 0.35, 0.35, ""),
                      Bound("c", "C", "upper", 0.6, 0.6, ""), Bound("d", "D", "upper", 0.5, 0.5, "")])
    assert (bounds.lower, bounds.upper) == (0.35, 0.5) and bounds.consistent
    assert bounds.clip(0.1) == 0.35 and bounds.clip(0.9) == 0.5 and bounds.clip(0.4) == 0.4
    assert bounds.tightness(0.255) == pytest.approx(0.095)
    assert sp.bound_clip({"lower": 0.35, "upper": None}, 0.1) == 0.35
    assert not combine([Bound("a", "A", "lower", 0.7, 0.7, ""), Bound("b", "B", "upper", 0.5, 0.5, "")]).consistent
    assert combine([]) is None


def test_bound_hint_reads_only_the_as_of_price_and_never_a_planted_later_one():
    fdv = "This market will resolve to Yes if the FDV is greater than the value 1 day after launch."
    target = Contract("t", "Predict.fun FDV above $50M one day after launch?", fdv, "pf-fdv")
    rung = Contract("c", "Predict.fun FDV above $1B one day after launch?", fdv, "pf-fdv", AS_OF - 30 * DAY,
                    to_ts("2027-12-31"))
    cache = PriceCache.__new__(PriceCache)
    cache.series = {
        "c": (np.array([AS_OF - DAY, AS_OF + DAY]), np.array([0.30, 0.90])),       # 0.90 is planted after as-of
        "t": (np.array([AS_OF - DAY, AS_OF + 7 * DAY]), np.array([0.5, 0.99])),
    }
    view = View(cache, AS_OF, target_id="t")
    found = pv.read_bounds(view, target, D_LAUNCH, ["c"], {"c": rung, "t": target}, AS_OF)
    assert [(b.side, b.value) for b in found] == [("lower", 0.30)]
    with pytest.raises(LeakError):
        view.price("c", AS_OF + DAY)
    with pytest.raises(LeakError):
        pv.read_bounds(view, target, D_LAUNCH, ["t"], {"c": rung, "t": target}, AS_OF)


# ------------------------------------------------------------------------------------------- prompts and deck

def test_reference_prompt_files_record_the_frozen_v3c_and_plain_texts():
    from scripts.signal_test.smoke import SYSTEM
    from scripts.signal_test.think_common import REFERENCE

    texts = pv.prompt_files()
    assert texts["V1.system.txt"] == SYSTEM + "\n" and texts["V2.system.txt"] == SYSTEM + "\n"
    assert texts["V1.user.txt"] == REFERENCE + "\n\n{details}\n"
    for v in ("V4", "V5", "V6", "V7"):
        assert "400 words" in texts[f"{v}.system.txt"] and "DIFFERENT market" in texts[f"{v}.system.txt"]
    assert '"confidence"' in texts["V5.system.txt"] and "Hard constraint" in texts["V6.system.txt"]
    assert "0.25" not in texts["V4.system.txt"]


def test_v6_and_v7_prompts_render_the_hint_lines():
    inp = {"B": 0.255, "baseline_bound": 0.39, "payload_relevance": {"clues": []},
           "bounds": {"lower": 0.39, "upper": None, "items": [
               {"side": "lower", "value": 0.39, "title": "Rung", "price": 0.39, "reason": "if this market resolves Yes "
                "the target must also resolve Yes"}]},
           "framework": {"name": "F-COMBINED", "p": 0.13}}
    v6 = pv.build_messages(inp, "V6")[1]["content"]
    assert v6.startswith("Baseline estimate B = 0.390") and "p ≥ 0.390" in v6
    v7 = pv.build_messages(inp, "V7")[1]["content"]
    assert v7.startswith("Baseline estimate B = 0.255") and "computes p = 0.130" in v7


def test_deck_page_relabels_the_trace_viewer_template():
    page = sp.deck_page("V4")
    assert "Prompt v4 · V4 traces" in page and 'const arms = ["B", "V", "V0", "P0", "P"];' in page
