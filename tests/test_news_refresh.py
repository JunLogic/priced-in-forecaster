"""Refresh + snapshots on synthetic fixtures. No network, no E:\\ data."""
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from implied.news import config as C
from implied.news import index, manifest as M, refresh, search, snapshot
from news_fixtures import FILES, gkg_zip, make_corpus

UTC = timezone.utc
START = datetime(2026, 3, 5, tzinfo=UTC)
NOW = datetime(2026, 3, 5, 6, 0, tzinfo=UTC)
UNTIL = datetime(2026, 3, 5, 2, 0, tzinfo=UTC)  # 8 slots of 15 min


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fake_fetch_factory(calls, fail_after=None, big=0):
    def fetch(url):
        stamp = url.rsplit("/", 1)[-1][:14]
        calls.append(stamp)
        if fail_after is not None and len(calls) > fail_after:
            raise OSError("boom")
        rows = [{"url": f"https://n.com/{stamp}/zebra-story", "title": f"Zebrafest news {stamp}"},
                {"url": f"https://n.com/{stamp}/b", "title": "Ordinary story " + stamp}]
        if stamp == "20260305010000":
            rows.append({"url": "https://n.com/unique", "title": "Quasarwidget breakthrough announced", "orgs": "quasarco"})
        body = gkg_zip(stamp, rows)
        if big:
            body += b"\0" * big
        return 200, {"content-length": str(len(body))}, body
    return fetch


@pytest.fixture()
def root(tmp_path):
    r = tmp_path / "ccnews"
    make_corpus(r, FILES)
    index.build(r, log=lambda *_: None)
    return r


def _run(root, **kw):
    calls = kw.pop("calls", [])
    args = dict(now=NOW, start=START, spacing=0, sleep=lambda s: None, min_free=0, canary_min_df=1,
                free_fn=lambda p: 10**12, fetch=fake_fetch_factory(calls), log=lambda *_: None)
    args.update(kw)
    return run(root, UNTIL, args), calls


def run(root, until, args):
    return refresh.run_refresh(root, until, **args)


def test_refresh_builds_new_snapshot_and_frozen_is_unchanged(root):
    ix, mf = root / "index.sqlite", root / "manifest.jsonl"
    before = (_sha(ix), _sha(mf), ix.stat().st_mtime_ns)
    sid0, h0 = snapshot.snapshot_info(None, root)
    out, calls = _run(root)
    assert out["status"] == "complete" and len(calls) == 8, out
    snap = out["snapshot"]
    assert snap["status"] == "built" and snap["leak_check"]["HARD_PASS"], snap
    assert (_sha(ix), _sha(mf), ix.stat().st_mtime_ns) == before  # frozen index + manifest: byte-identical
    assert snapshot.snapshot_info(None, root, verify=True) == (sid0, h0) == ("frozen-v1", before[0])
    sid, h = snapshot.snapshot_info(snap["snapshot_id"], root, verify=True)
    assert sid == snap["snapshot_id"] and h == _sha(snapshot.index_path(sid, root)) != h0
    assert snap["covered_until"] == "2026-03-05T02:00:00Z" and snap["refresh_files_ok"] == 8


def test_news_search_takes_snapshot_id_and_carries_hash(root):
    out, _ = _run(root)
    sid = out["snapshot"]["snapshot_id"]
    as_of = datetime(2026, 3, 5, 3, 0, tzinfo=UTC)
    new = search.search_snapshot("quasarwidget", as_of, snapshot_id=sid, root=root)
    assert new["snapshot_id"] == sid and new["snapshot_sha256"] == out["snapshot"]["index_sha256"]
    assert len(new["hits"]) == 1 and new["hits"][0]["first_seen"] == "2026-03-05T01:00:00Z"
    old = search.search_snapshot("quasarwidget", as_of, root=root)  # default = frozen-v1: never sees refreshed news
    assert old["snapshot_id"] == "frozen-v1" and old["hits"] == []
    assert search.search_snapshot("clayton", as_of, snapshot_id=sid, root=root)["hits"]  # frozen part is inside
    # crawl time >= as_of is excluded: the document first seen 01:00 is invisible at as_of 01:00
    at = datetime(2026, 3, 5, 1, 0, tzinfo=UTC)
    assert search.search_snapshot("quasarwidget", at, snapshot_id=sid, root=root)["hits"] == []
    with pytest.raises(FileNotFoundError):
        search.search_snapshot("x", as_of, snapshot_id="refresh-nope", root=root)


def test_resume_after_interruption(root):
    calls: list = []
    out1 = refresh.run_refresh(root, UNTIL, now=NOW, start=START, spacing=0, sleep=lambda s: None, min_free=0,
                               free_fn=lambda p: 10**12, fetch=fake_fetch_factory(calls, fail_after=3),
                               log=lambda *_: None, canary_min_df=1)
    assert out1["status"] == "errors" and out1["files_ok"] == 3
    assert out1["covered_until"] == "2026-03-05T00:45:00Z"  # contiguous prefix only
    assert out1["snapshot"]["status"] == "built" and out1["snapshot"]["snapshot_id"] == "refresh-20260305T0045Z"
    calls2: list = []
    out2, _ = _run(root, calls=calls2)
    assert out2["status"] == "complete" and len(calls2) == 5  # only the missing 5 slots were fetched
    assert out2["snapshot"]["snapshot_id"] == "refresh-20260305T0200Z"
    assert snapshot.list_snapshots(root) == ["frozen-v1", "refresh-20260305T0045Z", "refresh-20260305T0200Z"]
    out3, calls3 = _run(root)  # a third run is a no-op
    assert calls3 == [] and out3["snapshot"]["status"] == "exists"


def test_cap_reached_stops_cleanly_and_refuses_at_start(root):
    out, calls = _run(root, cap_bytes=800, reserve=300)
    assert out["status"] == "cap" and 0 < len(calls) < 8
    assert out["bytes_total"] <= 800
    assert out["snapshot"]["status"] == "built"  # the contiguous part is still indexed
    out2, calls2 = _run(root, cap_bytes=800, reserve=300)  # already at the cap: refuses to fetch anything
    assert out2["status"] == "cap" and calls2 == []


def test_free_space_refusal(root):
    out, calls = _run(root, free_fn=lambda p: 149 * 10**9, min_free=150 * 10**9)
    assert out["status"] == "refused_disk" and calls == []
    assert not (root / C.REFRESH_MANIFEST).exists()
    # enough free for the start check but not for the copy of the frozen index: no snapshot is started
    n = {"i": 0}

    def free(p):
        n["i"] += 1
        return 150 * 10**9 + 10**6 if n["i"] <= 12 else 150 * 10**9 - 1
    out2, _ = _run(root, free_fn=free, min_free=150 * 10**9, reserve=1)
    assert out2["status"] == "disk" or out2.get("snapshot", {}).get("status") == "refused_disk"
    assert not list((root / "snapshots").glob("refresh-*/snapshot.json")) if (root / "snapshots").exists() else True


def test_until_in_future_refused_and_clamped_to_safety_lag(root):
    out, calls = _run(root, now=UNTIL - timedelta(hours=1))
    assert out["status"] == "refused_future" and calls == []
    # until == now is allowed but clamped to now - 2 h
    out2, calls2 = _run(root, now=UNTIL + timedelta(hours=1))
    assert out2["status"] == "complete" and out2["effective_until"]
    assert out2["effective_until"] == _iso(UNTIL + timedelta(hours=1) - C.REFRESH_SAFETY_LAG)
    assert all(parse(c) + timedelta(minutes=15) <= UNTIL for c in calls2)


def _iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def parse(stamp):
    return datetime.strptime(stamp, "%Y%m%d%H%M%S").replace(tzinfo=UTC)


def test_refresh_never_refetches_frozen_files_and_cli_registered(root):
    start = datetime(2026, 3, 1, tzinfo=UTC)
    calls = []
    refresh.run_refresh(root, datetime(2026, 3, 1, 4, tzinfo=UTC), now=datetime(2026, 3, 1, 12, tzinfo=UTC),
                        start=start, spacing=0, sleep=lambda s: None, min_free=0, free_fn=lambda p: 10**12,
                        fetch=fake_fetch_factory(calls), build=False, log=lambda *_: None)
    assert "20260301000000" not in calls and "20260301120000" not in calls and calls  # frozen stamps skipped
    from implied.news.cli import COMMANDS
    assert "refresh" in COMMANDS and "snapshot-info" in COMMANDS


def test_the_command_prints_one_json_object_and_its_log_on_stderr(root, monkeypatch, capsys):
    """RR6-M1: pilot_day.ps1 gives standard output to ConvertFrom-Json; a log line there stopped every day run."""
    real = refresh.run_refresh
    monkeypatch.setattr(refresh, "run_refresh", lambda r, until, **kw: real(r, until, now=NOW, start=START, sleep=lambda s: None, min_free=0,
                        free_fn=lambda p: 10**12, fetch=fake_fetch_factory([]), canary_min_df=1, **{**kw, "spacing": 0}))
    rc = refresh.cli_main(["--until", UNTIL.isoformat(), "--root", str(root)])
    got = capsys.readouterr()
    out = json.loads(got.out)
    assert rc == 0 and out["status"] == "complete" and out["snapshot"]["status"] == "built"
    assert "start: plan" in got.err and "end:" in got.err


def test_leak_check_catches_planted_future_document(root):
    out, _ = _run(root)
    sid = out["snapshot"]["snapshot_id"]
    import sqlite3
    ix = snapshot.index_path(sid, root)
    con = sqlite3.connect(ix)
    con.execute("UPDATE docs SET first_seen = first_seen + 86400 WHERE stamp = '20260305010000'")
    con.commit(); con.close()
    c = index.connect(ix, readonly=True)
    leak = refresh.refresh_leak_check(c, M.load(snapshot.snapshots_dir(root) / sid / "manifest.jsonl"), root,
                                      START, parse("20260305020000"), min_df=1)
    assert not leak["HARD_PASS"] and leak["R1_bad_stamp"] > 0
    with pytest.raises(RuntimeError):
        snapshot.snapshot_meta(sid, root, verify=True)  # the registry hash no longer matches the tampered file
