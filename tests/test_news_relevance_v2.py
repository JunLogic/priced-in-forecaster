"""relevance-v2: the pure rule, on hand-made cases (the synthetic-corpus test is in test_news_fastsearch.py)."""
from implied.news.relevance_v2 import RULE_VERSION_V2, rarest_terms, relevant_v2

T = ["arizona", "state", "mine", "inspector"]
DF = {"arizona": 900, "state": 50000, "mine": 700, "inspector": 80}


def test_rule_name_and_rarest_term():
    assert RULE_VERSION_V2 == "relevance-v2"
    assert rarest_terms(T, DF) == {"inspector"}
    assert rarest_terms(["a1", "b1"], {"a1": 3, "b1": 3}) == {"a1", "b1"}
    assert rarest_terms(["a1", "b1"], {"a1": 3}) == set()  # b1 never occurs: nothing can be relevant


def test_two_common_words_are_not_enough():
    assert not relevant_v2(T, ["state", "mine"], ["state", "mine"], DF)  # the smoke false positive
    assert relevant_v2(T, ["arizona", "inspector"], ["arizona", "inspector", "mine"], DF)


def test_each_condition_is_needed():
    assert not relevant_v2(T, ["inspector"], ["arizona", "inspector", "mine"], DF)  # one title term
    assert not relevant_v2(T, ["arizona", "inspector"], ["arizona", "inspector"], DF)  # 2 of 4 < 60%
    assert not relevant_v2(T, ["arizona", "state", "mine"], ["arizona", "state", "mine"], DF)  # rarest missing
    assert not relevant_v2(["anthropic"], ["anthropic"], ["anthropic"], {"anthropic": 5})  # < 2 key terms
    assert relevant_v2(["anthropic", "ipo"], ["anthropic", "ipo"], ["anthropic", "ipo"], {"anthropic": 5, "ipo": 9})
    assert not relevant_v2(["anthropic", "ipo"], ["anthropic", "ipo"], ["anthropic", "ipo"], {"anthropic": 0, "ipo": 9})


def test_share_rounds_up():
    t5 = ["a1", "b1", "c1", "d1", "e1"]
    df = {k: i + 1 for i, k in enumerate(t5)}
    assert relevant_v2(t5, ["a1", "b1"], ["a1", "b1", "c1"], df)  # 3 of 5 = 60%
    assert not relevant_v2(t5, ["a1", "b1"], ["a1", "b1"], df)
