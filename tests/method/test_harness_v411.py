"""harness-v0.4.11: the code of a dash in a web address is not a percentage (third Asia run: a good try was thrown away for it)."""
from implied.method.harness.odds_seen import odds_in

Q = {"text": "Will China’s Central Military Commission have at least seven members after the 21st Party Congress?", "resolution_criteria": "YES if seven or more members are listed.", "edge_cases": []}
SEEN = 'Bureau of the Workers%27 Party of Korea","url":" en.wikipedia.org "},{"title":"2020%E2%80%9325 term of the Central Military Commission of the Communist Party of China chance"'


def test_a_dash_in_a_web_address_is_no_percentage():
    assert odds_in('Kalshi: "2020%E2%80%9325 term of the Central Military Commission, seven members"', Q)[0] == []  # harness-v0.4.10 gave a hit of 0.8 here
    assert odds_in(SEEN, Q)[0] == [] and odds_in(SEEN.lower(), Q)[0] == []


def test_real_percentages_are_still_seen_beside_such_an_address():
    assert odds_in(SEEN + " Polymarket gives the Central Military Commission an 80% chance of seven members.", Q)[0][0]["value"] == 0.8
    # a table without spaces: no lead byte holds only digits, so nothing is blanked
    assert odds_in("Kalshi: Central Military Commission seven members 30%40%50% chance", Q)[0]
    assert odds_in("Bookmakers say 20%C2%A080% chance that the Central Military Commission has seven members", Q)[0]
