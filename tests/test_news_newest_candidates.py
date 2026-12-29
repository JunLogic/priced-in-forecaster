"""Skill change of 21 Dec 2026: over MAX_CANDIDATES the news search ranks the NEWEST candidates, not the oldest; below the
cap nothing changes. The reference here is written from scratch (plain Python over every document), not from search.py."""
import math
import random
from collections import Counter

import pytest

from implied.news import search as S
from implied.news.index import build, connect
from tests.news_fixtures import FILES, make_corpus

WORDS = "senate clayton oil mine state inspector arizona treaty vote budget court judge launch rocket".split()


def _random_files(seed=5, n_files=8, per=25, month="03"):
    rng = random.Random(seed)
    return {f"2026{month}{f + 1:02d}120000": [
        {"url": f"https://x{rng.randrange(5)}.com/{month}{f}-{i}/" + "-".join(rng.sample(WORDS, 2)),
         "title": " ".join(rng.choices(WORDS, k=rng.randrange(2, 8))), "orgs": ";".join(rng.sample(WORDS, rng.randrange(0, 3)))}
        for i in range(per)] for f in range(n_files)}


@pytest.fixture
def con(tmp_path):
    make_corpus(tmp_path, {**FILES, **_random_files()})
    build(tmp_path, log=lambda *_: None)
    c = connect(tmp_path / "index.sqlite", readonly=True)
    yield c
    c.close()


def reference(con, terms, as_of, k, cap, newest):
    """Every document first seen before as_of; the candidates are those with a term in title, entities or URL slug; over
    ``cap`` keep the newest (first_seen, then id, descending) or the lowest ids; BM25 with as-of statistics; top k."""
    t_as = int(as_of.timestamp())
    docs = con.execute("SELECT id, first_seen, title_t, ents_t, url_t, dl FROM docs WHERE first_seen < ?", (t_as,)).fetchall()
    n, avgdl = len(docs), sum(d[5] for d in docs) / len(docs)
    has = lambda d, t: t in d[2].split() or t in d[3].split() or t in d[4].split()  # noqa: E731
    idf = {t: math.log(1 + (n - sum(has(d, t) for d in docs) + 0.5) / (sum(has(d, t) for d in docs) + 0.5)) for t in terms}
    cand = [d for d in docs if any(has(d, t) for t in terms)]
    cand.sort(key=(lambda d: (-d[1], -d[0])) if newest else (lambda d: d[0]))
    cand = cand[:cap]
    out = []
    for did, fs, tt, et, ut, dl in cand:
        ct, ce, cu = Counter(tt.split()), Counter(et.split()), Counter(ut.split())
        s = 0.0
        for t in terms:
            tf = S.W_TITLE * ct.get(t, 0) + S.W_ENTS * ce.get(t, 0) + S.W_URL * cu.get(t, 0)
            if tf:
                s += idf[t] * tf * (S.K1 + 1) / (tf + S.K1 * (1 - S.B + S.B * dl / avgdl))
        out.append((-s, -fs, did))
    return [did for _, _, did in sorted(out)[:k]]


def test_over_the_cap_the_newest_candidates_are_ranked(con, monkeypatch):
    monkeypatch.setattr(S, "MAX_CANDIDATES", 30)
    as_of = S.parse_as_of("2026-03-08T13:00:00Z")
    terms = ["state", "vote", "court"]
    info = {}
    new = [h.doc_id for h in S.search(con, "", as_of, 10, terms=terms, order="newest_first", info=info)]
    old = [h.doc_id for h in S.search(con, "", as_of, 10, terms=terms, order="lowest_id")]
    assert info["capped"] is True and info["n_ranked"] == 30 and info["order"] == "newest_first"
    assert new == reference(con, terms, as_of, 10, 30, newest=True)
    assert old == reference(con, terms, as_of, 10, 30, newest=False)
    assert new != old                                     # the change is real on this corpus
    newest = sorted(con.execute("SELECT first_seen FROM docs WHERE first_seen < ?", (int(as_of.timestamp()),)).fetchall())[-1][0]
    fs = {h.doc_id: S.parse_as_of(h.first_seen) for h in S.search(con, "", as_of, 10, terms=terms, order="newest_first")}
    assert max(fs.values()).timestamp() == newest        # the newest matching day is among the hits now


def test_below_the_cap_the_hits_are_exactly_the_old_ones(con):
    rng = random.Random(1)
    n_hits = 0
    for _ in range(40):
        terms = rng.sample(WORDS + ["zorblax", "absentterm"], rng.randrange(1, 5))
        as_of = S.parse_as_of(f"2026-03-0{rng.randrange(1, 9)}T13:00:00Z")
        info = {}
        a = S.search(con, "", as_of, 10, terms=terms, order="newest_first", info=info)
        b = S.search(con, "", as_of, 10, terms=terms, order="lowest_id")
        assert [(h.doc_id, h.score, h.matched) for h in a] == [(h.doc_id, h.score, h.matched) for h in b]
        assert info["capped"] is False
        if a:
            assert [h.doc_id for h in a] == reference(con, terms, as_of, 10, S.MAX_CANDIDATES, newest=True)
        n_hits += len(a)
    assert n_hits > 100


def test_newest_means_first_seen_not_the_id(tmp_path, monkeypatch):
    """A day added to the index later (a gap filled) gets higher ids but older dates: it is NOT the newest."""
    late = _random_files(seed=9, n_files=2, per=25, month="02")       # February, built after March
    make_corpus(tmp_path, {**FILES, **_random_files()})
    build(tmp_path, log=lambda *_: None)
    make_corpus(tmp_path, {**FILES, **_random_files(), **late})
    build(tmp_path, log=lambda *_: None)
    con = connect(tmp_path / "index.sqlite", readonly=True)
    try:
        assert con.execute("SELECT max(id) FROM docs WHERE first_seen < ?", (int(S.parse_as_of("2026-03-01").timestamp()),)).fetchone()[0] \
            > con.execute("SELECT min(id) FROM docs WHERE first_seen > ?", (int(S.parse_as_of("2026-03-05").timestamp()),)).fetchone()[0]
        monkeypatch.setattr(S, "MAX_CANDIDATES", 30)
        as_of = S.parse_as_of("2026-03-08T13:00:00Z")
        terms = ["state", "vote", "court"]
        assert [h.doc_id for h in S.search(con, "", as_of, 10, terms=terms, order="newest_first")] == reference(con, terms, as_of, 10, 30, newest=True)
    finally:
        con.close()


def test_an_unknown_order_is_refused(con):
    with pytest.raises(ValueError, match="order"):
        S.search(con, "", S.parse_as_of("2026-03-08"), 10, terms=["state"], order="random")


def test_the_cli_reports_the_candidate_rule(con, tmp_path, capsys, monkeypatch):
    import json
    monkeypatch.setattr(S, "MAX_CANDIDATES", 30)
    path = con.execute("PRAGMA database_list").fetchone()[2]
    assert S.cli_main(["state vote court", "--as-of", "2026-03-08T13:00:00Z", "--index", path, "--order", "newest_first"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["candidates"] == {"order": "newest_first", "max_candidates": 30, "n_ranked": 30, "capped": True}


def test_the_skill_asks_for_the_newest_and_the_pilot_keeps_the_old_order():
    from pathlib import Path

    from implied.method.runners import local_tools as LT
    skill = LT.skill_news_search("x.sqlite")
    assert (skill.src / "implied" / "news" / "search.py").resolve() == Path(S.__file__).resolve()
    assert skill.argv("q", "t")[-2:] == ["--order", "newest_first"] and "newest-first" in LT.NEWS_SEARCH_RULE
    assert S.CANDIDATE_ORDER == "lowest_id" and "--order" not in LT.NewsSearch(index="x.sqlite").argv("q", "t")


def test_the_fast_way_gives_the_same_newest_hits(con, monkeypatch):
    """With the document table the fast search answers; it must agree with the definition in both orders."""
    from implied.news import fastsearch as F
    monkeypatch.setattr(S, "MAX_CANDIDATES", 30)
    path = con.execute("PRAGMA database_list").fetchone()[2]
    as_of, terms = S.parse_as_of("2026-03-08T13:00:00Z"), ["state", "vote", "court"]
    F.ensure_doc_table(path)
    assert F.exact_search(con, terms, as_of, 10, cap=30) is not None
    for order in S.ORDERS:
        info = {}
        assert [h.doc_id for h in S.search(con, "", as_of, 10, terms=terms, order=order, info=info)] == \
            reference(con, terms, as_of, 10, 30, newest=order == "newest_first")
        assert info == {"order": order, "max_candidates": 30, "n_ranked": 30, "capped": True}


def test_reports_label_the_change():
    from implied.method.harness.page import snapshot_line
    from implied.method.runners.local_tools import NEWS_SEARCH_RULE
    line = snapshot_line({"as_of": "2026-12-21T10:06:00Z"}, {"snapshot": {"as_of": "2026-12-21T10:06:00Z"},
                         "news": {"source": "gkg", "covered_until": "2026-12-21T08:00:00Z", "search_rule": NEWS_SEARCH_RULE}})
    assert "news index to 2026-12-21 08:00 UTC (newest-first candidates over 400,000" in line
    assert "newest-first" not in snapshot_line({"as_of": "2026-12-21T10:06:00Z"}, {"news": {"source": "none"}})
