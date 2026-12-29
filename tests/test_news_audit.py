"""News context leak audit (scripts/posthoc/news_audit.py): pure helpers on synthetic data, no network."""

import datetime as dt
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

import pytest

from implied.forecaster import exclusions
from implied.forecaster.exclusions import ExcludedEventError, check_events

ROOT = Path(__file__).resolve().parents[1]
POSTHOC = os.path.join(ROOT, "scripts", "posthoc")


def _load(name):
    spec = importlib.util.spec_from_file_location(f"posthoc_{name}", os.path.join(POSTHOC, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


na = _load("news_audit")
UTC = dt.timezone.utc


def _line(task_id, as_of, split="train", event="EVA", title="Will the Senate confirm Jane Doe as Director?"):
    prompt = "Reference point: ...\n\n" + json.dumps({"question": title, "as_of_date": as_of,
                                                     "clues": [{"question": "c", "price": 0.4, "strength": 0.2}]})
    return json.dumps({"as_of": as_of, "b": 0.38, "category": "politics", "event_id": event, "prompt": prompt,
                       "split": split, "stratum": "isolated", "target_p": 0.99, "target_source": "realised_t7",
                       "task_id": task_id, "v12_p": 0.5})


def test_cutoff_is_midnight_utc_and_strict():
    c = na.cutoff_of("2026-02-08")
    assert c == dt.datetime(2026, 2, 8, tzinfo=UTC)
    rows = [["timestamp", "original", "statuscode"],
            ["20260207235959", "u", "200"], ["20260208000000", "u", "200"], ["20260207120000", "u", "200"],
            ["20260207235958", "u", "301"]]
    assert na.last_before(rows, c)["timestamp"] == "20260207235959"
    assert na.last_before(rows[:1], c) is None and na.last_before([], c) is None
    start, end = na.gdelt_window(c)
    assert end == "20260207235959" and start == "20260109000000"


def test_strip_row_drops_truth_and_clues():
    row = na.strip_row(json.loads(_line("masked:kalshi:EVA-X:2026-02-08:h7", "2026-02-08")))
    assert set(row) == {"task_id", "event_id", "as_of", "split", "category", "title"}
    assert "0.99" not in json.dumps(row) and row["title"].startswith("Will the Senate")


def _plant(monkeypatch, tmp_path, kalshi=()):
    p = tmp_path / "excluded.json"
    p.write_text(json.dumps({"kalshi_events": {e: {"reasons": ["cohort"], "market_ids": []} for e in kalshi},
                             "polymarket_events": {}}), encoding="utf-8")
    monkeypatch.setattr(exclusions, "EXCLUSION_FILE", p)


def test_sample_is_seeded_train_kalshi_before_d49_and_guarded(monkeypatch, tmp_path):
    _plant(monkeypatch, tmp_path)
    lines = [_line(f"masked:kalshi:EV{i}-X:2026-0{1 + i % 8}-1{i % 9}:h7", f"2026-0{1 + i % 8}-1{i % 9}",
                   event=f"EV{i}") for i in range(40)]
    lines += [_line("masked:kalshi:TUNE-X:2026-10-01:h7", "2026-10-01", split="tune", event="TUNE"),
              _line("masked:polymarket:pm-x:2026-03-01:h7", "2026-03-01", event="pm"),
              _line("masked:kalshi:LATE-X:2026-12-02:h7", "2026-12-02", event="LATE")]
    a, b = na.sample_tasks(lines, n=20, seed=0), na.sample_tasks(list(reversed(lines)), n=20, seed=0)
    assert [r["task_id"] for r in a] == [r["task_id"] for r in b]  # order-independent, seeded
    assert all(r["split"] == "train" and r["event_id"].startswith("EV") for r in a)
    _plant(monkeypatch, tmp_path, kalshi=[r["event_id"] for r in a[:1]])
    with pytest.raises(ExcludedEventError):
        na.sample_tasks(lines, n=20, seed=0)


def test_committed_audit_table_passes_d54_guard():
    path = ROOT / "docs" / "build" / "NEWS_AUDIT_2026-12-11.md"
    if not path.exists():
        pytest.skip("audit table not rendered yet")
    rows = re.findall(r"\| `masked:kalshi:([^:`]+):(\d{4}-\d\d-\d\d):h7` \| `([^`]+)` \|", path.read_text(encoding="utf-8"))
    assert len(rows) == 20
    assert all(na.cutoff_of(d) < na.D49 for _, d, _ in rows)
    check_events([e for _, _, e in rows], "news audit table")
    exclusions.check_ids([f"kalshi:{t}" for t, _, _ in rows], "news audit table")


def test_keywords_from_title_only():
    assert na.title_keywords("Will Jay Clayton be confirmed as Director of National Intelligence before Aug 1, 2026?") \
        == ["jay", "clayton", "confirmed", "director"]
    assert na.title_keywords("X re-launches Vine in 2026? — Before 2027") == ["launches", "vine"]


def test_redirects_refused_and_location_parsed():
    loc = "https://web.archive.org/web/20260209031500id_/https://apnews.com/"
    assert na.location_ts(loc) == "20260209031500"
    assert na.location_ts("https://web.archive.org/web/20260209031500/https://apnews.com/") == "20260209031500"
    assert na.location_ts(None) is None
    with pytest.raises(na.RedirectRefused):
        na.check_raw_redirect(302, loc, "20260207235959")
    na.check_raw_redirect(200, None, "20260207235959")
    assert na.raw_url("20260207235959", "https://apnews.com/") == \
        "https://web.archive.org/web/20260207235959id_/https://apnews.com/"


def test_date_scan_flags_asof_day_and_later_only():
    c = na.cutoff_of("2026-02-08")
    text = "Posted Feb. 7, 2026. Vote set for March 3, 2026. Updated 8 February 2026. Old: Jan 2, 2025."
    f = na.date_flags(text, c, iso=False)
    assert (f["on_asof_day"], f["after_asof"]) == (1, 1) and f["max_date"] == "2026-03-03"
    g = na.date_flags('{"dateModified":"2026-02-10T04:00:00Z","datePublished":"2026-02-07T22:00"}', c)
    assert (g["on_asof_day"], g["after_asof"]) == (0, 1)
    assert na.find_dates("Feb 30, 2026") == []


def test_visible_text_skips_scripts_and_counts_embeds():
    page = ('<html><head><script src="a.js"></script><script>var d="2026-09-09"</script><link href="s.css" '
            'rel=stylesheet></head><body><h1>Hello &amp; bye</h1><img src="x.png"><iframe src="f"></iframe></body>')
    t = na.visible_text(page)
    assert "Hello & bye" in t and "2026-09-09" not in t
    assert na.count_embedded(page) == 4


def test_outcome_hits_need_title_keywords():
    kw = ["clayton", "confirmed", "director"]
    assert na.outcome_hits("Clayton was confirmed as director on Tuesday.", kw)
    assert not na.outcome_hits("The bill passed the House.", kw)
    # front pages are lists of lines: a hit must not span lines
    assert not na.outcome_hits("Clayton hearing today\nDirector of a museum\nBill approved", kw)


def test_polite_get_backs_off_then_returns(monkeypatch):
    monkeypatch.setattr(na.time, "sleep", lambda s: None)
    answers = iter([(429, {}, b"", 0.1), (503, {}, b"", 0.1), (200, {}, b"ok", 0.2)])
    status, _, body, _, attempts = na.polite_get("u", 0, get=lambda url: next(answers))
    assert (status, body, attempts) == (200, b"ok", 3)


def test_decode_gzip_and_deflate():
    import gzip
    import zlib
    assert na.decode_body(gzip.compress(b"<html>x</html>"), None) == b"<html>x</html>"
    assert na.decode_body(zlib.compress(b"abc"), "deflate") == b"abc"
    assert na.decode_body(b"plain", None) == b"plain"


def test_gkg_slots_end_at_or_before_asof():
    c = na.cutoff_of("2026-07-05")
    slots = na.gkg_slots(c)
    assert slots[0] == "20260704234500" and slots[-1] == "20260704000000"
    assert all(na.parse_ts14(s) + dt.timedelta(minutes=15) <= c for s in slots)


def test_gkg_rows_and_keyword_match():
    f = [""] * 27
    f[1], f[4] = "20260704234500", "https://example.com/clayton-confirmed"
    f[16] = "3#7#20#2026#100;4#7#21#0#200;1#0#0#2027#5"  # codebook: 3 = full date, 4 = no year
    f[26] = "<PAGE_TITLE>Senate panel weighs Clayton for director</PAGE_TITLE>"
    rows = na.gkg_rows("\t".join(f) + "\nshort\tline")
    assert len(rows) == 1 and rows[0]["dates"] == [dt.date(2026, 7, 20)] and rows[0]["md"] == [(7, 21)]
    assert na.mentions_after(rows[0], dt.date(2026, 7, 20))  # 21 July, year assumed
    assert not na.mentions_after(rows[0], dt.date(2026, 7, 21))
    assert na.mentions_after({"dates": [], "md": [(2, 30)]}, dt.date(2026, 1, 1)) is False  # invalid day ignored
    assert na.keyword_match(rows[0], ["jay", "clayton", "confirmed", "director"])
    assert not na.keyword_match(rows[0], ["vine", "launches"])


def test_gdelt_seen_parse():
    assert na.gdelt_seen("20260207T153000Z") == dt.datetime(2026, 2, 7, 15, 30, tzinfo=UTC)
    assert na.gdelt_seen("bad") is None
