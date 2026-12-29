"""scripts/method/compress_snapshots.ps1 on small throwaway snapshots (Windows PowerShell)."""

import gzip
import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell")
PS1 = Path(__file__).resolve().parents[2] / "scripts" / "method" / "compress_snapshots.ps1"
OLD, NEW, BANK = "refresh-20261201T0115Z", "refresh-20261205T0115Z", "20261201T010005Z"
DATA = bytes(random.Random(0).choices(range(8), k=3_000_000))


@pytest.fixture
def w(tmp_path):
    for sid, until in ((OLD, "2026-12-01T01:15:00Z"), (NEW, "2026-12-05T01:15:00Z")):
        d = tmp_path / "news" / "snapshots" / sid
        d.mkdir(parents=True)
        (d / "index.sqlite").write_bytes(DATA)
        (d / "snapshot.json").write_text(json.dumps({"index_sha256": hashlib.sha256(DATA).hexdigest(), "covered_until": until}))
    for arm in ("b", "g0"):
        b = tmp_path / "launch/runs/method/live-pilot" / f"pilot-{BANK}-{arm}"
        (b / f"forecast_kalshi_KXA_{BANK}").mkdir(parents=True)
        (b / "batch.json").write_text(json.dumps({"config": {"news_snapshot": {"id": OLD}}}))
    return tmp_path


def scored(w, bank=BANK, kind="price_t_plus_7"):
    d = w / "t7"
    d.mkdir(exist_ok=True)
    (d / "forecast.json").write_text("{}")
    (d / "resolutions.jsonl").write_text(json.dumps({"payload": {"task_id": f"forecast:kalshi:KXA:{bank}", "kind": kind}}) + "\n")
    return "-Scored", str(d)


def run(w, *args, sid=OLD):
    p = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(PS1), "-SnapshotId", sid,
                        "-Checkout", str(w / "launch"), "-NewsRoot", str(w / "news"), "-OriginalsDir", str(w / "orig"), *args],
                       capture_output=True, text=True, timeout=90)
    return p.returncode, " ".join((p.stdout + p.stderr).split())


def files(w):
    return {str(p.relative_to(w)): p.read_bytes() for p in w.rglob("*") if p.is_file()}


def test_copy_is_checked_then_the_original_is_moved_and_restore_brings_it_back(w):
    rc, out = run(w, *scored(w))
    d = w / "news/snapshots" / OLD
    assert rc == 0, out
    assert not (d / "index.sqlite").exists() and gzip.decompress((d / "index.sqlite.gz").read_bytes()) == DATA
    assert (w / "orig" / f"{OLD}.index.sqlite").read_bytes() == DATA
    assert "moved" in (w / "orig/moves.log").read_text(encoding="utf-8-sig") and not list(d.glob("*.part"))
    rc, out = run(w, *scored(w))
    assert rc == 0 and "already done" in out
    rc, out = run(w, "-Restore")
    assert rc == 0 and (d / "index.sqlite").read_bytes() == DATA and (d / "index.sqlite.gz").exists(), out


def test_dry_run_changes_nothing_and_estimates(w):
    a = scored(w)
    before = files(w)
    rc, out = run(w, *a, "-DryRun")
    assert rc == 0 and "saving about" in out and files(w) == before


def test_a_void_day_needs_its_reason(w):
    rc, out = run(w, "-NotScored", "void day", "-DryRun")
    assert rc == 0 and "not scored: void day" in out


@pytest.mark.parametrize("change, args, said", [
    (None, lambda w: (), "no day-7 result given for bank"),
    (None, lambda w: scored(w, bank="20261130T010005Z"), "no day-7 result given for bank"),
    (None, lambda w: scored(w, kind="outcome"), "no day-7 result given for bank"),
    ("nobatch", lambda w: scored(w), "no pilot batch used it"),
    ("bytes", lambda w: scored(w), "registered SHA-256; nothing was changed"),
    ("badgz", lambda w: scored(w), "does not unpack to the same SHA-256; the original stays"),
    ("part", lambda w: scored(w), "interrupted run"),
    ("wal", lambda w: scored(w), "in use"),
    ("future", lambda w: scored(w), "day 7 is only reached"),
    ("halfscored", lambda w: scored(w), "not a finished day-7 scoring")])
def test_refused_and_the_original_stays(w, change, args, said):
    d = w / "news/snapshots" / OLD
    a = args(w)
    if change == "nobatch":
        for p in (w / "launch").rglob("batch.json"):
            p.write_text('{"config": {"news_snapshot": {"id": "refresh-other"}}}')
    elif change == "bytes":
        (d / "index.sqlite").write_bytes(DATA[:-1] + b"x")
    elif change == "badgz":
        (d / "index.sqlite.gz").write_bytes(gzip.compress(DATA[:-1]))
    elif change == "part":
        (d / "index.sqlite.gz.part").write_bytes(b"x")
    elif change == "wal":
        (d / "index.sqlite-wal").write_bytes(b"x")
    elif change == "future":
        m = json.loads((d / "snapshot.json").read_text())
        (d / "snapshot.json").write_text(json.dumps({**m, "covered_until": "2199-01-01T00:00:00Z"}))
    elif change == "halfscored":
        os.replace(w / "t7/forecast.json", w / "elsewhere.json")
    before = files(w)
    rc, out = run(w, *a)
    assert rc != 0 and said in out, out
    assert files(w) == before


@pytest.mark.parametrize("sid, said", [("frozen-v1", "never touched"), (NEW, "newest snapshot"), ("..\\x", "not a day snapshot")])
def test_frozen_newest_and_odd_names_are_refused(w, sid, said):
    before = files(w)
    rc, out = run(w, "-NotScored", "x", sid=sid)
    assert rc != 0 and said in out and files(w) == before


def test_dry_run_of_a_file_over_2_gb(w):
    """The real index has 8.5 GB: file positions over the 32-bit range (a sparse file, so no 3 GB are written)."""
    ix = w / "news/snapshots" / OLD / "index.sqlite"
    subprocess.run(["fsutil", "sparse", "setflag", str(ix)], check=True, capture_output=True)
    with open(ix, "r+b") as f:
        f.truncate(3 << 30)
    rc, out = run(w, "-NotScored", "void day", "-DryRun")
    assert rc == 0 and "3.00 GB ->" in out, out
