"""harness-v0.4.12: a market's number one sentence after the market's name (missed in a transcript of the frozen batch, found by a reader)."""
from implied.method.harness.odds_seen import odds_in

Q = {"text": "Will a resolution finding anyone in contempt of Congress pass the House before Jan 1, 2027?", "resolution_criteria": "YES if such a resolution passes the House.", "edge_cases": []}
SEEN = ("- **Prediction market:** A Kalshi-based market asked whether the House would hold anyone in contempt before January 1, 2027. It showed about 47% for that window, "
        "but that is a market price, not a record of events.")


def test_a_price_in_the_sentence_after_the_market_is_seen():
    hits = odds_in(SEEN, Q)[0]
    assert [h["value"] for h in hits] == [0.47] and hits[0]["kind"] == "betting"  # harness-v0.4.11 found nothing here


def test_a_number_that_only_follows_a_market_is_not():
    assert odds_in("A Kalshi market asked whether the House would hold anyone in contempt. Turnout in the last House vote was 47%.", Q)[0] == []
    assert odds_in("The House voted on contempt. It showed that 47% of members were absent.", Q)[0] == []
