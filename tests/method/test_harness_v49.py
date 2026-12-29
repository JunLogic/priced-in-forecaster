"""harness-v0.4.9: two counts that name the same cases by different years are joined without counting anybody twice."""
import json
from pathlib import Path

from implied.method.harness import counts as C


def _count(cases, k=None):
    k = sum(y for _, y, _ in cases) if k is None else k
    n = len(cases)
    return {"kind": "history", "p": (k + 1) / (n + 2), "lo": 0.0, "hi": 1.0, "weak": False, "sentence": "s", "said": f"{k} of {n}.", "source_label": "x", "source_url": "https://a.org/x", "note": None,
            "n": n, "k": k, "rule": "r", "pages": None, "cases": [{"case": c, "yes": y, "how": h} for c, y, h in cases]}


FIRST = [("Conservative Churchill 1940", False, "left in 1955"), ("Labour Wilson 1963", False, "left in 1976"), ("SNP Wilson 1979", False, "left in 1990"), ("Labour John Smith 1992", False, "died in 1994"),
         ("Conservative Duncan Smith 2001", False, "left in 2003"), ("Conservative Badenoch 2024", False, "still leader")]
SECOND = [("Churchill 1955", False, "ended 21 April"), ("Wilson 1976", False, "ended 5 April"), ("Smith 1994", False, "died 12 May"), ("Duncan Smith 2003", False, "ended 6 November"), ("Swinson 2019", False, "ended 13 December")]


def test_a_leader_named_by_the_first_and_by_the_last_year_is_one_case():
    for x, y in ((FIRST, SECOND), (SECOND, FIRST)):
        out = C.pool(_count(x), _count(y))
        assert (out["k"], out["n"]) == (0, 7) and "Together that is 0 of 7 different cases" in out["sentence"]


def test_the_same_name_in_another_year_stays_a_case_of_its_own():
    a = [("Li Peng 1997", True, "kept his seat"), ("Hu Jintao 2007", True, "kept his seat"), ("Wen Jiabao 2007", True, "kept his seat"), ("Zhu Rongji 1997", True, "kept"), ("Jiang Zemin 1997", True, "kept")]
    b = [("Li Peng 2002", False, "retired"), ("Hu Jintao 2012", False, "retired")]
    assert C.pool(_count(a), _count(b))["n"] == 7
    assert not C.same_other_year({"case": "Li Peng", "how": "left in 2002"}, {"case": "Li Peng 2002", "how": ""})


def test_two_lists_that_disagree_about_one_person_leave_them_out():
    a = FIRST[:5] + [("Labour Starmer 2020", True, "left in 2026")]
    out = C.pool(_count(a), _count([("Starmer 2026", False, "ended 17 July"), ("Swinson 2019", False, "ended 13 December")]))
    assert (out["k"], out["n"]) == (0, 6) and "leaving out 1 on which the two counts disagree" in out["sentence"]


def test_a_leader_called_may_is_a_person():
    assert C.same_other_year({"case": "Conservative May 2016", "how": "left in 2019"}, {"case": "May 2019", "how": "ended June to July"})
    assert not C.same_case("May 2019", "June 2019")


def test_the_terms_of_australian_prime_ministers_stay_thirty_different_cases():
    """The review's test: our own list of 30 terms, one of them missing in the first count."""
    terms = [(c["case"], c["yes"], c["how"]) for c in json.loads((Path(__file__).parents[1] / "fixtures" / "pm_terms.json").read_text(encoding="utf-8"))]
    assert len(terms) == 30
    for i in range(30):
        for x, y in ((terms[:i] + terms[i + 1:], terms), (terms, terms[:i] + terms[i + 1:])):
            assert C.pool(_count(x), _count(y))["n"] == 30
    assert C.pool(_count(terms[::2]), _count(terms[1::2]))["n"] == 30 and C.pool(_count(terms[:15]), _count(terms[15:]))["n"] == 30


def test_a_year_that_only_stands_near_the_end_joins_nothing():
    for a, how, b in (("Hurricane season 2020", "passing the record of 2005", "Hurricane season 2005"), ("Trump 2016", "won, lost in 2020", "Trump 2020"), ("Li Peng 1997", "stayed until 2002", "Li Peng 2002"),
                      ("Menzies 1949", "led into the 1951 election", "Menzies 1951")):
        assert not C.same_other_year({"case": a, "how": how}, {"case": b, "how": ""})
    assert C.same_other_year({"case": "Kennedy 1999", "how": "left in January 2006"}, {"case": "Kennedy 2006", "how": "ended 7 January"})
