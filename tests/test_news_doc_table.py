"""The document table file next to an index: the same hits as the definition, and no read of the whole docs table per search.

Why (20 Dec 2026, void pilot day): ``search`` counted every document again in each call and read up to 400,000 candidate rows. On
the 8.5 GB index that took 91 s per search in the scheduled run, so 16 of 17 runs ran out of time."""
import json
import os
import random

import numpy as np
import pytest

from implied.news import fastsearch as F
from implied.news import index, refresh, search as S, snapshot
from implied.news.index import connect
from tests.news_fixtures import FILES, gkg_zip, make_corpus
from tests.test_news_fastsearch import WORDS, _random_files

# U+19B0 is a letter for ``textnorm`` and a separator for the FTS tokeniser: FTS finds "court" in the one word "court\u19b0zz", the
# definition counts no "court" there. Those documents get a posting score that is too high; the other 150 tie exactly.
ODD = {"20260310120000": [{"url": f"https://odd.com/{i}/x", "title": f"{w}\u19b0zz ruling {w}\u19b0qq"}
                          for i, w in enumerate(["court", "senate", "budget", "court", "vote"])]
       + [{"url": f"https://tie.com/{i}", "title": "court ruling today"} for i in range(150)]}


@pytest.fixture
def ix(tmp_path):
    make_corpus(tmp_path, {**FILES, **_random_files(), **ODD})
    index.build(tmp_path, log=lambda *_: None)
    return tmp_path / "index.sqlite"


def _slow(sql):
    """Statements that read the whole docs table or every candidate row."""
    return [s for s in sql if "sum(dl)" in s or "FROM docs d WHERE d.id IN (SELECT rowid" in s or "FROM docs NOT INDEXED" in s]


def _searches(ix, n=60, k=10):
    """(the full hits of n seeded searches, the SQL statements run)."""
    rng, sql, out = random.Random(5), [], []
    con = connect(ix, readonly=True)
    con.set_trace_callback(sql.append)
    for _ in range(n):
        terms = rng.sample(WORDS + ["zorblax", "absentterm", "ruling"], rng.randrange(1, 5))
        as_of = S.parse_as_of(f"2026-03-{rng.randrange(1, 12):02d}T{rng.choice(['12:00:00', '13:00:00', '00:00:01'])}Z")
        out.append(S.search(con, "", as_of, k, terms=terms))
    con.close()
    return out, sql


@pytest.mark.parametrize("k", [1, 10, 200])
def test_exactly_the_same_hits_without_reading_the_corpus(ix, k):
    before, sql0 = _searches(ix, k=k)
    assert sum(map(len, before)) > 40 and _slow(sql0)
    F.ensure_doc_table(ix)
    after, sql1 = _searches(ix, k=k)
    assert after == before  # ids, scores (no rounding), order, matched terms
    assert not _slow(sql1)


def test_the_candidate_cap_is_the_same(ix, monkeypatch):
    monkeypatch.setattr(S, "MAX_CANDIDATES", 30)
    before, _ = _searches(ix)
    F.ensure_doc_table(ix)
    after, sql = _searches(ix)
    assert after == before and not _slow(sql)
    monkeypatch.setattr(S, "MAX_CANDIDATES", 10**6)
    assert _searches(ix)[0] != after


def test_the_fixture_really_has_words_the_two_ways_count_differently(ix):
    """Else the re-scoring step could be removed without a failing test."""
    con = connect(ix, readonly=True)
    fi, t_as = F.FastIndex(con), 2**31
    differs = 0
    for t in ("senate", "budget", "court"):
        cand, bound, _, df = fi.scores([t], t_as)
        n, dl = fi._corpus_stats(t_as, None)
        for p, b in zip(cand, bound):
            row = con.execute(f"SELECT {S.ROW_COLS} FROM docs d WHERE d.id = ?", (int(fi.ids[p]),)).fetchone()
            true = -S.score_row(row, [t], {t: F._idf(n, df[t])}, dl / n, t_as)[0]
            assert true <= b
            differs += true < b
    con.close()
    assert differs


def test_other_scripts_use_the_definition(ix):
    F.ensure_doc_table(ix)
    con, sql = connect(ix, readonly=True), []
    con.set_trace_callback(sql.append)
    assert S.search(con, "στάτε senate", S.parse_as_of("2026-03-12"), 5) and _slow(sql)
    con.close()


@pytest.mark.parametrize("how", ["missing", "other_index", "broken", "no_zip"])
def test_a_table_that_does_not_fit_is_not_used(ix, how):
    want, _ = _searches(ix)
    p = F.ensure_doc_table(ix)
    with np.load(p) as z:
        d = {c: z[c] for c in z.files}
    d["dl"] = d["dl"][::-1] * 3  # wrong lengths: using them would change the scores
    if how == "missing":
        p.rename(p.with_suffix(".old"))
    elif how == "other_index":
        d["index_id"] = d["index_id"] + 1
        np.savez(p, **d)
    elif how == "broken":
        raw = bytearray(p.read_bytes())
        raw[len(raw) // 2] ^= 255
        p.write_bytes(raw)
    else:
        p.write_text("[1]", encoding="utf-8")
    got, sql = _searches(ix)
    assert got == want and _slow(sql)
    F.ensure_doc_table(ix)  # repaired
    got, sql = _searches(ix)
    assert got == want and not _slow(sql)


def test_an_index_that_grew_gets_a_new_table(ix):
    F.ensure_doc_table(ix)
    con = connect(ix)
    index.index_file(con, "x.gkg.csv.zip", "20260320000000", gkg_zip("20260320000000", [
        {"url": "https://n.com/q", "title": "Quasarwidget vote on budget"}]), "0" * 64)
    con.close()
    st = ix.stat()
    os.utime(ix, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    for again in (False, True):
        con = connect(ix, readonly=True)
        assert [h.url for h in S.search(con, "quasarwidget", S.parse_as_of("2026-03-21"))] == ["https://n.com/q"]
        con.close()
        assert (F.load_doc_table(ix) is not None) is again
        F.ensure_doc_table(ix)


def test_a_pilot_batch_never_reads_the_corpus_per_search(ix):
    """registered_news is called once per batch, by B and by G0: after it, no search pays for the corpus."""
    from implied.method.runners import arms
    root, sid = ix.parent, "refresh-20260320T0000Z"
    d = snapshot.snapshots_dir(root) / sid
    d.mkdir(parents=True)
    (d / "index.sqlite").write_bytes(ix.read_bytes())
    (d / "snapshot.json").write_text(json.dumps({"snapshot_id": sid, "index_sha256": snapshot.sha256_file(ix)}), encoding="utf-8")
    _, index_path, ref = arms.registered_news(sid, root)
    assert ref["sha256"] == snapshot.sha256_file(ix) == snapshot.sha256_file(index_path)  # the index itself is untouched
    assert not _slow(_searches(index_path)[1])


def test_the_leak_check_uses_the_fast_path_and_says_where_it_is(tmp_path, monkeypatch):
    from tests.test_news_refresh import _run
    root = tmp_path / "ccnews"
    make_corpus(root, FILES)
    index.build(root, log=lambda *_: None)
    seen, lines, real = [], [], refresh.refresh_leak_check
    monkeypatch.setattr(refresh, "refresh_leak_check",
                        lambda con, *a, **kw: seen.append(F.load_doc_table(F.index_file_of(con)) is not None) or real(con, *a, **kw))
    out, _ = _run(root, log=lambda *a: lines.append(" ".join(map(str, a))))
    assert out["snapshot"]["status"] == "built" and seen == [True]
    text = "\n".join(lines)
    for part in ("copy the frozen index", "leak check: as-of 1/3", "leak check: done", "hash the index"):  # 20 Dec: 4 h without a line
        assert part in text, text


def test_canaries_are_the_words_without_an_earlier_document(ix):
    """make_canaries asks for one earlier document instead of counting them: the same words."""
    from implied.news.leak import make_canaries
    con, sql = connect(ix, readonly=True), []
    n = 0
    for day in range(1, 11):
        as_of = S.parse_as_of(f"2026-03-{day:02d}T06:00:00Z")
        t0 = int(as_of.timestamp())
        sql.clear()
        con.set_trace_callback(sql.append)
        got = make_canaries(con, as_of, window_days=3, n=50, min_df=2)
        con.set_trace_callback(None)
        assert not any("count(*)" in s for s in sql)
        words = set()
        for tt, et in con.execute("SELECT title_t, ents_t FROM docs WHERE first_seen >= ? AND first_seen < ?", (t0, t0 + 3 * 86400)):
            words |= {w for w in (tt + " " + et).split() if len(w) >= 5 and w.isalpha()}
        for w in words:
            earlier = con.execute("SELECT count(*) FROM docs WHERE id IN (SELECT rowid FROM fts WHERE fts MATCH ?) AND first_seen < ?",
                                  (f'"{w}"', t0)).fetchone()[0]
            assert not (w in got and earlier)
            docs = sum(w in (a + " " + b).split() for a, b in con.execute(
                "SELECT title_t, ents_t FROM docs WHERE first_seen >= ? AND first_seen < ?", (t0, t0 + 3 * 86400)))
            assert (w in got) == (earlier == 0 and docs >= 2), w
        n += len(got)
    con.close()
    assert n


def test_many_documents_whose_bound_is_too_high(tmp_path):
    """300 titles whose postings count "court" three times and the definition once: the search has to read past them."""
    rng = random.Random(1)
    rows = [{"url": f"https://b.com/{i}", "title": "court\u19b0zz court\u19b0qq court" if i < 300 else
             " ".join(["court"] * rng.randrange(1, 3) + ["senate"] * rng.randrange(0, 4))} for i in range(500)]
    make_corpus(tmp_path, {"20260310120000": rows})
    index.build(tmp_path, log=lambda *_: None)
    ix = tmp_path / "index.sqlite"
    F.ensure_doc_table(ix)
    con, as_of = connect(ix, readonly=True), S.parse_as_of("2026-03-12T00:00:00Z")
    for k in (1, 3, 10, 50, 64, 65, 200, 400):
        assert S.search(con, "", as_of, k, terms=["court"]) == S._search_by_rows(con, ["court"], as_of, k), k
    con.close()


def test_a_text_row_without_its_document_counts_for_nothing(ix):
    con = connect(ix)
    ids = [r[0] for r in con.execute("SELECT id FROM docs WHERE id % 7 = 0 OR id = (SELECT max(id) FROM docs)")]
    con.executemany("DELETE FROM docs WHERE id = ?", [(i,) for i in ids])
    con.commit()
    con.close()
    before, _ = _searches(ix)
    F.ensure_doc_table(ix)
    after, _ = _searches(ix)
    assert after == before


def test_a_failed_write_leaves_no_half_file(ix, monkeypatch):
    def refuse(*a):
        raise PermissionError("in use")
    monkeypatch.setattr(F.os, "replace", refuse)
    with pytest.raises(PermissionError):
        F.ensure_doc_table(ix)
    assert not list(ix.parent.glob("*.tmp"))
