"""fastsearch must give the same ranking as search.search; coverage-full end to end on a synthetic corpus."""
import json
import random

import pytest

from implied.news import coverage_full as CF
from implied.news import search as S
from implied.news.fastsearch import FastIndex
from implied.news.index import build, connect
from tests.news_fixtures import FILES, make_corpus

WORDS = "senate clayton oil mine state inspector arizona treaty vote budget court judge launch rocket".split()


def _random_files(seed=3, n_files=8, per=25):
    rng = random.Random(seed)
    files = {}
    for f in range(n_files):
        stamp = f"202603{f + 1:02d}120000"
        files[stamp] = [{"url": f"https://x{rng.randrange(5)}.com/{f}-{i}/" + "-".join(rng.sample(WORDS, 2)),
                         "title": " ".join(rng.choices(WORDS, k=rng.randrange(2, 8))),
                         "orgs": ";".join(rng.sample(WORDS, rng.randrange(0, 3)))} for i in range(per)]
    return files


@pytest.fixture
def corpus(tmp_path):
    make_corpus(tmp_path, {**FILES, **_random_files()})
    build(tmp_path, log=lambda *_: None)
    con = connect(tmp_path / "index.sqlite", readonly=True)
    yield tmp_path, con
    con.close()


def _key(h):
    return (h.doc_id, round(h.score, 9), h.first_seen, h.matched, h.matched_core)


@pytest.mark.parametrize("mod", [None, (20, 10)])
def test_same_hits_as_the_committed_search(corpus, mod):
    _, con = corpus
    fi = FastIndex(con)
    rng = random.Random(0)
    n_hits = 0
    for _ in range(40):
        terms = rng.sample(WORDS + ["zorblax", "absentterm"], rng.randrange(1, 5))
        as_of = S.parse_as_of(f"2026-03-0{rng.randrange(1, 9)}T13:00:00Z")
        a = S.search(con, "", as_of, 10, terms=terms, doc_mod=mod)
        b, info = fi.search(terms, as_of, 10, doc_mod=mod)
        assert [_key(h) for h in a] == [_key(h) for h in b]
        assert len(info["title_terms"]) == len(b)
        n_hits += len(b)
    assert n_hits > 100


def test_cap_reproduces_the_committed_limit(corpus, monkeypatch):
    _, con = corpus
    fi = FastIndex(con)
    monkeypatch.setattr(S, "MAX_CANDIDATES", 30)
    as_of = S.parse_as_of("2026-03-08T13:00:00Z")
    terms = ["state", "vote", "court"]
    a = S.search(con, "", as_of, 10, terms=terms, order="lowest_id")   # the committed (pre-21 Dec) candidate order
    b, info = fi.search(terms, as_of, 10, cap=30)
    assert info["n_candidates"] > 30 and [_key(h) for h in a] == [_key(h) for h in b]
    assert [_key(h) for h in fi.search(terms, as_of, 10)[0]] != [_key(h) for h in b]


def test_no_document_at_or_after_as_of(corpus):
    _, con = corpus
    fi = FastIndex(con)
    as_of = S.parse_as_of("2026-03-02T12:00:00Z")  # equal to a file stamp: excluded
    hits, info = fi.search(["zorblax", "launch"], as_of, 50)
    assert hits and all(S.parse_as_of(h.first_seen) < as_of for h in hits)
    assert info["df"]["zorblax"] == 0


def test_coverage_full_end_to_end(corpus, tmp_path):
    root, _ = corpus
    qs = {"questions": [
        {"qid": "q1", "question": "Will the Clayton nomination pass the Senate?", "as_of": "2026-03-02", "venue": "kalshi", "category": "politics"},
        {"qid": "q2", "question": "Zorblax launch by March?", "as_of": "2026-03-02", "venue": "kalshi", "category": "tech"},
        {"qid": "q3", "question": "Arizona state mine inspector winner?", "as_of": "2026-03-07", "venue": "polymarket", "category": "elections"}]}
    qp = tmp_path / "qs.json"
    qp.write_text(json.dumps(qs), encoding="utf-8")
    out = tmp_path / "cov.json"
    assert CF.cli_main(["--root", str(root), "--questions", str(qp), "--out", str(out)]) == 0
    r = json.loads(out.read_text(encoding="utf-8"))
    assert set(r["readings"]) == set(CF.READINGS) and r["label"] == "PARTIAL"  # the plan is not the synthetic corpus
    per = {k: {x["qid"]: x["covered"] for x in v} for k, v in r["per_question"].items()}
    assert per["v1_uncapped"]["q1"] and not per["v2"]["q2"]  # zorblax is first seen after as_of
    assert "title" not in json.dumps(r["per_question"]).lower()  # no third-party headlines in the committed file
    assert (root / "handcheck_FULL_v2.txt").exists()
