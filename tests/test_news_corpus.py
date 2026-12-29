"""Tests of src/implied/news on synthetic fixtures: plan, downloader, parser, index, strict as-of search, coverage rule,
leak checks (planted leaks must be caught), Wayback guards, D-54/D-49 on the committed sample. No network, no E:\\ data."""
from __future__ import annotations

import gzip
import hashlib
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from implied.news import config as C
from implied.news import coverage, download, gkg, index, leak, manifest as M, plan, questions, search, textnorm, wayback_guard
from news_fixtures import FILES, gkg_zip, make_corpus

UTC = timezone.utc
NEWS_SRC = Path(__file__).resolve().parents[1] / "src" / "implied" / "news"


# ---------- plan ----------
def test_plan_slots_strictly_before_asof_and_before_dec1():
    pl = plan.build_plan()
    assert pl and len({p.stamp for p in pl}) == len(pl)
    last_as_of = max(plan.asof_grid())
    assert last_as_of <= C.GRID_END
    assert max(plan.parse_stamp(p.stamp) for p in pl) < datetime(2026, 12, 1, tzinfo=UTC)
    for p in pl:
        as_of = datetime.fromisoformat(p.as_of).replace(tzinfo=UTC)
        t = plan.parse_stamp(p.stamp)
        assert as_of - timedelta(days=C.WINDOW_DAYS) <= t < as_of  # never at or after as-of
        assert (p.j % C.STRIDE) == 0


def test_plan_order_is_progressive_and_hash_stable():
    pl = plan.build_plan()
    ranks = [p.rank for p in pl]
    assert ranks == sorted(ranks)
    assert plan.plan_hash(pl) == plan.plan_hash(plan.build_plan())
    # the newest slot of every as-of date comes first
    n_dates = len(plan.asof_grid())
    assert all(p.j == 0 for p in pl[:n_dates])
    assert plan.vdc(0) == 0 and plan.vdc(1) == 0.5 and plan.vdc(2) == 0.25 and plan.vdc(3) == 0.75


def test_committed_plan_matches_code():
    f = C.EVAL_DIR / "plan.txt"
    if not f.exists():
        pytest.skip("no committed plan")
    assert f.read_text(encoding="utf-8").replace("\r\n", "\n") == plan.plan_text(plan.build_plan())


# ---------- downloader ----------
def _fake_fetch(sizes=None, missing=()):
    calls = []

    def fetch(url):
        calls.append(url)
        stamp = url.rsplit("/", 1)[1].split(".")[0]
        if stamp in missing:
            return 404, {}, b""
        body = b"x" * (sizes or 1000)
        return 200, {"content-length": str(len(body)), "last-modified": "Mon, 05 Jan 2026 00:03:42 GMT"}, body

    fetch.calls = calls
    return fetch


def _small_plan(n=6):
    return plan.build_plan()[:n]


def test_download_cap_stops_cleanly_and_resumes(tmp_path):
    f = _fake_fetch(1000)
    d = download.Downloader(tmp_path, _small_plan(), cap_bytes=3500, reserve=1000, spacing=0, fetch=f,
                            sleep=lambda s: None, free_fn=lambda p: 10**12)
    out = d.run()
    assert out["status"] == "cap" and out["files_ok"] == 3 and out["bytes_total"] == 3000  # 3000 + 1000 > 3500
    recs = M.load(tmp_path / "manifest.jsonl")
    assert all(r["sha256"] == hashlib.sha256(b"x" * 1000).hexdigest() for r in recs.values())
    assert not (tmp_path / "download.lock").exists()
    # rerun with a larger cap resumes: nothing refetched
    f2 = _fake_fetch(1000)
    d2 = download.Downloader(tmp_path, _small_plan(), cap_bytes=10**6, reserve=1000, spacing=0, fetch=f2,
                             sleep=lambda s: None, free_fn=lambda p: 10**12)
    out2 = d2.run()
    assert out2["status"] == "complete" and out2["files_ok"] == 6 and len(f2.calls) == 3


def test_download_records_404_and_stops_on_low_disk_and_stop_file(tmp_path):
    pl = _small_plan(3)
    f = _fake_fetch(1000, missing={pl[1].stamp})
    d = download.Downloader(tmp_path, pl, spacing=0, fetch=f, sleep=lambda s: None, free_fn=lambda p: 10**12)
    out = d.run()
    assert out["files_ok"] == 2 and out["files_missing"] == 1
    d2 = download.Downloader(tmp_path / "b", pl, min_free=10**12, spacing=0, fetch=_fake_fetch(), sleep=lambda s: None,
                             free_fn=lambda p: 10**12 + 5)
    assert d2.run()["status"] == "disk"
    (tmp_path / "c").mkdir()
    (tmp_path / "c" / "STOP").write_text("x")
    d3 = download.Downloader(tmp_path / "c", pl, spacing=0, fetch=_fake_fetch(), sleep=lambda s: None, free_fn=lambda p: 10**12)
    assert d3.run()["status"] == "stopped"


def test_download_refuses_while_another_live_pid_holds_the_lock(tmp_path, monkeypatch):
    (tmp_path / "download.lock").write_text("424242 now\n")
    monkeypatch.setattr(download, "pid_alive", lambda pid: True)
    d = download.Downloader(tmp_path, _small_plan(2), spacing=0, fetch=_fake_fetch(), sleep=lambda s: None)
    assert d.run()["status"] == "locked"


def test_manifest_tolerates_torn_last_line(tmp_path):
    p = tmp_path / "m.jsonl"
    M.append(p, {"name": "a", "status": "ok", "bytes": 5})
    with open(p, "a") as f:
        f.write('{"name": "b", "sta')
    assert list(M.load(p)) == ["a"]


# ---------- parser / index ----------
def test_gkg_parse_and_url_date():
    rows = list(gkg.read_zip_bytes(gkg_zip("20260301000000", FILES["20260301000000"])))
    assert rows[0].title == "Senate hearing for Clayton nomination" and rows[0].domain == "example.com"
    assert gkg.url_date("https://a.com/2026/02/28/x") == "2026-02-28" and gkg.url_date("https://a.com/x") is None


def _build(tmp_path, files=FILES):
    make_corpus(tmp_path, files)
    out = index.build(tmp_path, log=lambda *_: None)
    return out, index.connect(tmp_path / "index.sqlite")


def test_index_first_seen_is_file_stamp_and_rebuild_is_noop(tmp_path):
    out, con = _build(tmp_path)
    assert out["files_indexed_now"] == 3 and out["n_docs"] == 9 and not out["refused"]
    fs = {r[0] for r in con.execute("SELECT first_seen FROM docs WHERE stamp='20260301120000'")}
    assert fs == {int(datetime(2026, 3, 1, 12, tzinfo=UTC).timestamp())}
    again = index.build(tmp_path, log=lambda *_: None)
    assert again["files_indexed_now"] == 0 and again["n_docs"] == 9


def test_index_drops_row_dated_after_its_own_file_and_refuses_bad_hash(tmp_path):
    files = {"20260301000000": [{"url": "https://a.com/x", "title": "Good row"},
                                {"url": "https://a.com/y", "title": "Future row", "date": "20260301123000"}]}
    out, con = _build(tmp_path, files)
    assert out["n_docs"] == 1
    assert con.execute("SELECT n_bad_date FROM files").fetchone()[0] == 1
    # tamper with a downloaded file: the next build refuses it
    make_corpus(tmp_path / "t2", {"20260302000000": [{"url": "https://a.com/z", "title": "Z"}]})
    (tmp_path / "t2" / "gkg" / "20260302" / "20260302000000.gkg.csv.zip").write_bytes(b"tampered")
    out2 = index.build(tmp_path / "t2", log=lambda *_: None)
    assert out2["refused"] and "sha256" in out2["refused"][0][1]


# ---------- strict as-of search ----------
def AS(s):
    return search.parse_as_of(s)


def test_search_excludes_stamp_equal_to_asof_and_later(tmp_path):
    _, con = _build(tmp_path)
    hits = search.search(con, "Clayton nomination", AS("2026-03-01T12:00:00"))
    assert {h.first_seen for h in hits} == {"2026-03-01T00:00:00Z"}  # the 12:00 file is NOT eligible at 12:00
    hits = search.search(con, "Clayton nomination", AS("2026-03-01T12:00:01"))
    assert {"2026-03-01T12:00:00Z", "2026-03-01T00:00:00Z"} == {h.first_seen for h in hits}
    assert search.search(con, "Clayton", AS("2026-03-01")) == []  # a bare date is 00:00 UTC: nothing is before it


def test_search_ranking_is_independent_of_later_documents(tmp_path):
    a, con_a = _build(tmp_path / "a", FILES) if (tmp_path / "a").mkdir() is None else None
    early = {k: v for k, v in FILES.items() if k < "20260302000000"}
    (tmp_path / "b").mkdir()
    _, con_b = _build(tmp_path / "b", early)
    qa = [(h.url, round(h.score, 9)) for h in search.search(con_a, "clayton nomination vote", AS("2026-03-02"))]
    qb = [(h.url, round(h.score, 9)) for h in search.search(con_b, "clayton nomination vote", AS("2026-03-02"))]
    assert qa == qb and qa  # same scores whether or not the later (post-as-of) documents are in the index


def test_tampered_index_first_seen_is_caught_by_manifest_check(tmp_path):
    _, con = _build(tmp_path)
    man = M.load(tmp_path / "manifest.jsonl")
    con.execute("UPDATE docs SET first_seen = 0 WHERE url LIKE '%clayton-vote'")  # a late doc made to look early
    con.commit()
    r = leak.check_hits_before_asof(con, _questions("2026-03-03"), man)
    assert r["H2_count"] > 0


# ---------- coverage rule ----------
def test_key_terms_and_rule():
    assert textnorm.key_terms("Will Jay Clayton be confirmed as DNI before June 2026?") == ["jay", "clayton", "confirmed", "dni"]
    assert textnorm.key_terms("Will the price of oil reach 2028?") == ["oil"]


def test_coverage_rule_two_shared_terms(tmp_path):
    _, con = _build(tmp_path)
    q = {"qid": "q0", "as_of": "2026-03-03", "venue": "kalshi", "category": "politics",
         "question": "Will Jay Clayton be confirmed?"}
    r = coverage.evaluate_question(con, q)
    assert r["covered"] and r["best_shared"] >= 2 and r["relevant_docs"]
    q1 = dict(q, qid="q1", question="Will oil demand slide?", as_of="2026-03-01T00:00:01")
    r1 = coverage.evaluate_question(con, q1)
    assert r1["covered"]  # "oil" and "price" both in the oil title
    q2 = dict(q, qid="q2", question="Will Clayton win?")  # one key term only -> cannot be covered
    assert not coverage.evaluate_question(con, q2)["covered"]
    q3 = dict(q, qid="q3", as_of="2026-03-01")  # nothing before 00:00 on 1 March
    assert not coverage.evaluate_question(con, q3)["covered"]
    s = coverage.summarize([r, r1, coverage.evaluate_question(con, q2), coverage.evaluate_question(con, q3)])
    assert s["n"] == 4 and s["covered"]["k"] == 2 and s["gate_passed"] is True  # 2/4 >= 0.40
    assert coverage.wilson(0, 0) == (0.0, 0.0)


# ---------- leak checks ----------
def _questions(as_of="2026-03-03"):
    return [{"qid": "q0", "as_of": as_of, "venue": "kalshi", "category": "politics",
             "question": "Will Jay Clayton be confirmed as nominee?"}]


def test_leakcheck_passes_on_clean_corpus_and_canaries_are_live(tmp_path):
    _, con = _build(tmp_path)
    man = M.load(tmp_path / "manifest.jsonl")
    r = leak.check_hits_before_asof(con, _questions(), man)
    assert r["H1_count"] == 0 and r["H2_count"] == 0 and r["n_hits_checked"] > 0
    assert leak.check_provenance(con, tmp_path, man)["H3_count"] == 0
    # Zorblax appears only in the 2 March 12:00 file: a canary for as-of 2026-03-02
    can = leak.make_canaries(con, AS("2026-03-02"), window_days=2, n=3, min_df=3)
    assert "zorblax" in can
    c = leak.check_canaries(con, ["2026-03-02"])  # default window 5 d, min_df 5
    assert c["H4_leak_count"] == 0
    assert search.search(con, "zorblax", AS("2026-03-02")) == []  # appears only after as-of
    assert search.search(con, "zorblax", AS("2026-03-03"))  # live for a later as-of
    assert leak.check_corpus_dates(con)["H5_docs_on_or_after_2026_12_01"] == 0


def test_leakcheck_catches_planted_manifest_mismatch_and_tampered_file(tmp_path):
    _, con = _build(tmp_path)
    man = M.load(tmp_path / "manifest.jsonl")
    bad = dict(man)
    bad["20260301000000.gkg.csv.zip"] = dict(man["20260301000000.gkg.csv.zip"], crawl_stamp="20260309000000")
    assert leak.check_hits_before_asof(con, _questions(), bad)["H2_count"] > 0  # crawl time after as-of
    p = tmp_path / "gkg" / "20260301" / "20260301000000.gkg.csv.zip"
    p.write_bytes(p.read_bytes() + b"\x00")  # hash no longer matches
    assert leak.check_provenance(con, tmp_path, man, n=50)["H3_count"] > 0


def test_leakcheck_review_scan_flags_post_asof_dates(tmp_path):
    files = {"20260301000000": [{"url": "https://a.com/2026/03/09/clayton-news", "title": "Clayton nomination on March 9, 2026"}]}
    _, con = _build(tmp_path, files)
    r = leak.review_scans(con, _questions("2026-03-02"))
    assert r["R1_url_date_after_asof_day"] == 1 and r["R2_title_date_after_asof_day"] == 1
    assert leak.text_dates("Due 2026-04-01 and May 5th, 2026") == [datetime(2026, 5, 5).date(), datetime(2026, 4, 1).date()]


def test_run_all_end_to_end(tmp_path):
    _build(tmp_path)
    qp = tmp_path / "q.json"
    qp.write_text(json.dumps({"questions": _questions()}))
    res = leak.run_all(tmp_path, qp, tmp_path / "index.sqlite", n_canary_dates=1)
    assert res["HARD_PASS"] is True
    summ, rows = coverage.run(tmp_path, qp, tmp_path / "index.sqlite", "TEST")
    assert summ["n"] == 1 and summ["plan"]["plan_files"] > 0


# ---------- Wayback guards (Prompt 56) ----------
def test_wayback_guard_rules():
    as_of = datetime(2026, 5, 2, tzinfo=UTC)
    ok = "https://web.archive.org/web/20260501120000id_/https://apnews.com/"
    assert wayback_guard.validate_raw_url(ok, "20260501120000", as_of) == ok
    for bad in ["https://web.archive.org/web/20260501120000/https://apnews.com/",  # default replay
                "https://web.archive.org/web/20260501120000if_/https://apnews.com/",
                "https://web.archive.org/web/20260502id_/https://apnews.com/",  # inexact ts
                "http://web.archive.org/web/20260501120000id_/https://apnews.com/"]:
        with pytest.raises(wayback_guard.WaybackRuleViolation):
            wayback_guard.validate_raw_url(bad, "20260501120000", as_of)
    with pytest.raises(wayback_guard.WaybackRuleViolation):  # capture at/after as-of
        wayback_guard.validate_raw_url("https://web.archive.org/web/20260502000000id_/https://x.com/", "20260502000000", as_of)
    with pytest.raises(wayback_guard.WaybackRuleViolation):
        wayback_guard.refuse_redirect(302)
    wayback_guard.refuse_redirect(200)
    wayback_guard.check_memento("Fri, 01 May 2026 12:00:00 GMT", "20260501120000")
    with pytest.raises(wayback_guard.WaybackRuleViolation):
        wayback_guard.check_memento("Fri, 01 May 2026 12:20:00 GMT", "20260501120000")


def test_wayback_guard_gzip_and_assets():
    html = b"<html><head><script>var d='2027-01-01'</script><style>x{}</style></head><body><p>Hello</p><img src='a.png'></body></html>"
    gz = gzip.compress(html)
    assert wayback_guard.decode_body(gz) == html and wayback_guard.decode_body(html) == html
    text, assets = wayback_guard.extract_text(gz)
    assert text == "Hello" and assets == 1 and wayback_guard.ASSET_FETCH_ALLOWED is False  # script text never scanned


def test_news_code_never_builds_a_default_replay_url():
    for p in NEWS_SRC.glob("*.py"):
        if p.name == "wayback_guard.py":
            continue
        src = p.read_text(encoding="utf-8")
        assert "web.archive.org" not in src, f"{p.name} must not fetch from the Wayback Machine"
        assert "gdeltproject.org/api" not in src and "api.gdeltproject" not in src  # never the DOC API


# ---------- questions: D-54, D-49, determinism ----------
def test_committed_sample_passes_d54_and_d49_guards():
    f = C.EVAL_DIR / "questions.json"
    if not f.exists():
        pytest.skip("no committed sample")
    from implied.forecaster.exclusions import check_events

    d = json.loads(f.read_text(encoding="utf-8"))
    qs = d["questions"]
    assert len(qs) == C.N_QUESTIONS and len({q["qid"] for q in qs}) == len(qs)
    check_events([q["event"] for q in qs], "test")  # raises ExcludedEventError on any D-54 event
    grid = {g.date().isoformat() for g in plan.asof_grid()}
    assert all(q["as_of"] in grid and "2026-01-01" <= q["as_of"] <= "2026-11-30" for q in qs)
    assert not any(q["category"] in questions.KALSHI_DENY_CATEGORIES or questions.PM_DENY.search(q["category"]) and q["venue"] == "polymarket" for q in qs)
    assert all(q["as_of"] < q["close_date"] for q in qs)
    assert d["seed"] == C.SAMPLE_SEED


def test_draw_is_deterministic_and_respects_caps():
    import random
    from collections import Counter

    class NoExcl:
        def has_event(self, e):
            return e == "BAD"

    cands = [{"venue": "kalshi", "event": f"E{i}", "series": f"S{i % 5}", "category": f"cat{i % 4}",
              "title": f"Event {i}?", "sub_title": "In 2026", "open_time": int(datetime(2026, 1, 1, tzinfo=UTC).timestamp()),
              "close_time": int(datetime(2026, 11, 1, tzinfo=UTC).timestamp())} for i in range(60)]
    cands.append(dict(cands[0], event="BAD", series="SB"))
    run = lambda: questions.draw(cands, 8, random.Random(3), lambda c: int(datetime(2026, 11, 2, tzinfo=UTC).timestamp()), Counter(), NoExcl())
    a, b = run(), run()
    assert a == b and len(a) == 8 and all(q["event"] != "BAD" for q in a)
    assert Counter(q["event"].split("-")[0] for q in a)  # runs
    assert all(q["question"].endswith("?") for q in a)  # "In 2026" sub-title dropped


def test_doc_mod_thinning_changes_statistics_but_never_adds_late_documents(tmp_path):
    _, con = _build(tmp_path)
    full = search.search(con, "zorblax launch", AS("2026-03-03"), 10)
    thin = search.search(con, "zorblax launch", AS("2026-03-03"), 10, doc_mod=(2, 1))
    assert len(thin) < len(full) and {h.url for h in thin} <= {h.url for h in full}
    assert all(h.first_seen < "2026-03-03T00:00:00Z" for h in thin)
    qp = tmp_path / "q.json"
    qp.write_text(json.dumps({"questions": _questions()}))
    summ, _ = coverage.run(tmp_path, qp, tmp_path / "index.sqlite", "TEST")
    assert set(summ["covered_share_when_indexed_docs_thinned_to"]) == {"0.25", "0.5", "0.75", "1.0"}
