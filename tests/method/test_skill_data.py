"""Daily skill data (WORKLIST_dec21b item 1): the refresh, the retention rule, the newest snapshot by default and its date in
every report. Offline: a fake Kalshi pull and a fake GDELT fetch, everything under tmp_path."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from implied.method.harness import cli, pack as P, page, skill_data as K, snapshot as S
from implied.method.harness.snapshot import Snapshot

from news_fixtures import gkg_zip
from tests.method.test_harness import _ladder_snapshot

REAL_ROOT = K.DEFAULT_ROOT  # read at import: during a test conftest points it at a temporary folder
ENV_ROOT = "IMPLIED_SKILL_DATA" in os.environ

UTC = timezone.utc
NOW = datetime(2026, 12, 20, 17, 30, tzinfo=UTC)
QUIET = lambda *_: None  # noqa: E731


def _write_snapshot(root: Path, when: datetime, news=None) -> Path:
    """A complete snapshot folder (the fixture ladder), as ``snapshot.take`` writes it."""
    import gzip
    snap = _ladder_snapshot()
    d = Path(root) / "snapshots" / when.strftime("%Y%m%dT%H%M%SZ")
    d.mkdir(parents=True)
    (d / "rows.json.gz").write_bytes(gzip.compress(json.dumps(snap.rows).encode()))
    (d / "events.json.gz").write_bytes(gzip.compress(json.dumps(snap.events).encode()))
    if news is not None:
        (d / "news.json").write_text(json.dumps(news), encoding="utf-8")
    (d / "snapshot.json").write_text(json.dumps({"snapshot_id": d.name, "as_of": int(when.timestamp())}), encoding="utf-8")
    return d


def _take(root, now=None, say=None, **kw):
    return _write_snapshot(Path(root).parent, datetime.fromtimestamp(now, UTC))


def _fetch(calls, bad=()):
    def fetch(url):
        stamp = url.rsplit("/", 1)[-1][:14]
        calls.append(stamp)
        if stamp in bad:
            return 404, {}, b""
        body = gkg_zip(stamp, [{"url": f"https://n.example/{stamp}", "title": f"Zebrafest update {stamp}"},
                               {"url": "https://n.example/first", "title": "Quasarwidget breakthrough"}])
        return 200, {"content-length": str(len(body))}, body
    return fetch


def _refresh(root, now=NOW, **kw):
    calls = kw.pop("calls", [])
    args = dict(now=now, take=_take, fetch=_fetch(calls), sleep=lambda s: None, free_fn=lambda p: 10 ** 12, window_days=1,
                stride=8, log=QUIET)
    args.update(kw)
    return K.refresh(root, **args), calls


# ------------------------------------------------------------------ the refresh
def test_refresh_writes_a_dated_folder_with_prices_and_news(tmp_path):
    out, calls = _refresh(tmp_path)
    assert out["ok"], out
    d = S.latest(tmp_path / "snapshots")
    assert d.name == "20261220T173000Z"
    n = json.loads((d / "news.json").read_text(encoding="utf-8"))
    assert n["covered_until"] == "2026-12-20T14:00:00Z"  # the last whole 2-hour step before now - 2 h
    assert len(calls) == n["files_ok"] and n["status"] == "fresh"
    snap = S.load(d)
    assert Path(snap.news["index"]).is_file() and Path(snap.news["index"]).is_relative_to(tmp_path)


def test_second_day_fetches_only_the_new_slots_into_the_same_index(tmp_path):
    out1, c1 = _refresh(tmp_path)
    out2, c2 = _refresh(tmp_path, now=NOW + timedelta(days=1))
    assert out2["ok"] and len(c2) == 12 and not set(c1) & set(c2)
    a, b = (S.load(tmp_path / "snapshots" / x) for x in ("20261220T173000Z", "20261221T173000Z"))
    assert a.news["index"] == b.news["index"] and a.news["covered_until"] < b.news["covered_until"]


def test_an_old_index_is_replaced_by_a_fresh_window_after_max_days(tmp_path):
    _refresh(tmp_path, max_days=3)
    old = S.load(S.latest(tmp_path / "snapshots")).news["index"]
    out, calls = _refresh(tmp_path, now=NOW + timedelta(days=4), max_days=3)
    new = S.load(S.latest(tmp_path / "snapshots")).news
    assert out["ok"] and new["index"] != old and new["covered_from"] == "2026-12-23T00:00:00Z"
    assert Path(old).is_file()  # still used by the older kept snapshot: not moved


def test_unused_old_index_is_moved_not_deleted(tmp_path):
    _refresh(tmp_path, max_days=3, keep=1)
    old = Path(S.load(S.latest(tmp_path / "snapshots")).news["index"])
    _refresh(tmp_path, now=NOW + timedelta(days=4), max_days=3, keep=1)
    assert not old.exists() and (tmp_path / "_old" / "news" / old.name).is_file()


def test_keeps_the_last_three_and_moves_older_ones(tmp_path):
    for i in range(5):
        out, _ = _refresh(tmp_path, now=NOW + timedelta(days=i))
    kept = sorted(p.name for p in (tmp_path / "snapshots").iterdir())
    moved = sorted(p.name for p in (tmp_path / "_old" / "snapshots").iterdir())
    assert len(kept) == 3 and len(moved) == 2 and max(moved) < min(kept)
    assert all((tmp_path / "_old" / "snapshots" / m / "rows.json.gz").is_file() for m in moved)  # whole folder, nothing lost


def test_size_cap_stops_the_news_download_but_not_the_prices(tmp_path):
    out, calls = _refresh(tmp_path, cap_bytes=1)
    assert not calls and out["news"]["status"] == "refused_cap" and not out["ok"]
    assert S.latest(tmp_path / "snapshots") is not None


def test_low_disk_leaves_the_space_to_the_pilot(tmp_path):
    out, calls = _refresh(tmp_path, free_fn=lambda p: K.MIN_FREE_BYTES - 1)
    assert not calls and out["news"]["status"] == "refused_disk"
    assert K.MIN_FREE_BYTES > 150 * 10 ** 9  # the pilot's own floor


def test_a_failed_news_step_keeps_yesterdays_index_and_says_so(tmp_path):
    _refresh(tmp_path)

    def broken(url):
        raise OSError("no network")
    out, _ = _refresh(tmp_path, now=NOW + timedelta(days=1), fetch=broken)
    n = S.load(S.latest(tmp_path / "snapshots")).news
    assert not out["ok"] and n["status"] == "stale" and n["covered_until"] == "2026-12-20T14:00:00Z"


def test_a_forecast_made_during_the_news_step_already_has_an_index(tmp_path):
    _refresh(tmp_path)
    seen = []

    def fetch(url):
        seen.append(S.load(S.latest(tmp_path / "snapshots")).news)
        raise OSError("stop here")
    _refresh(tmp_path, now=NOW + timedelta(days=1), fetch=fetch)
    assert seen and seen[0]["covered_until"] == "2026-12-20T14:00:00Z" and seen[0]["status"] == "stale"


def test_a_failed_price_pull_is_reported_and_moves_nothing(tmp_path):
    for i in range(3):
        _refresh(tmp_path, now=NOW + timedelta(days=i))

    def broken(root, **kw):
        raise RuntimeError("GET failed")
    out, _ = _refresh(tmp_path, now=NOW + timedelta(days=3), take=broken)
    assert not out["ok"] and "GET failed" in out["prices"]["error"]
    assert len(list((tmp_path / "snapshots").iterdir())) == 3 and not (tmp_path / "_old" / "snapshots").exists()


def test_a_missing_slot_is_final_and_does_not_block(tmp_path):
    out, calls = _refresh(tmp_path, fetch=_fetch([], bad=("20261220000000",)))
    assert out["ok"] and out["news"]["files_missing"] == 1


def test_dry_run_reads_and_writes_nothing(tmp_path):
    root = tmp_path / "skill"
    calls = []
    out = K.refresh(root, now=NOW, dry_run=True, take=_take, fetch=_fetch(calls), log=QUIET, free_fn=lambda p: 10 ** 12)
    assert out["dry_run"] and out["plan"]["news_files_to_fetch"] > 900 and not calls and not root.exists()


def test_a_second_refresh_at_the_same_time_is_refused(tmp_path):
    tmp_path.joinpath("refresh.lock").write_text(f"{os.getppid()} x", encoding="utf-8")
    out, calls = _refresh(tmp_path, pid_alive=lambda p: True)
    assert out["status"] == "locked" and not calls and not (tmp_path / "snapshots").exists()
    out, _ = _refresh(tmp_path, pid_alive=lambda p: False)  # a dead owner's lock does not block for ever
    assert out["ok"]


def test_polymarket_is_not_read_before_2027_01_04(tmp_path):
    out, _ = _refresh(tmp_path)
    assert out["polymarket"].startswith("skipped") and "2027-01-04" in out["polymarket"]


def test_the_default_root_is_outside_every_pilot_folder():
    assert str(REAL_ROOT).endswith("skill_data") or ENV_ROOT  # on Linux the E: path is one name
    for bad in ("ccnews", "priced-in-launch74", "pilot_plans", "pilot_logs"):
        assert bad not in str(REAL_ROOT)
        with pytest.raises(ValueError):
            K.refresh(Path("E:/priced-in-pc") / bad / "x", dry_run=True, log=QUIET)


# ------------------------------------------------------------------ /forecast uses the newest one
@pytest.fixture()
def roots(tmp_path, monkeypatch):
    monkeypatch.setattr(K, "DEFAULT_ROOT", tmp_path / "skill")
    monkeypatch.setattr(S, "DEFAULT_ROOT", tmp_path / "harness" / "snapshots")

    def no_pull(*a, **k):
        raise AssertionError("no live pull expected")
    monkeypatch.setattr(S, "take", no_pull)
    return tmp_path


def test_forecast_uses_the_newest_skill_snapshot_by_default(roots, capsys):
    old = datetime.now(UTC) - timedelta(hours=40)
    _write_snapshot(roots / "skill", old - timedelta(days=1))
    d = _write_snapshot(roots / "skill", old)
    _write_snapshot(roots / "harness", old - timedelta(days=2))
    for arg in (None, "latest"):
        assert cli.get_snapshot(arg).snapshot_id == d.name
    assert "hours old" in capsys.readouterr().err  # an old snapshot is used, with a warning


def test_without_skill_data_the_old_rule_still_holds(roots):
    d = _write_snapshot(roots / "harness", datetime.now(UTC) - timedelta(hours=1))
    assert cli.get_snapshot(None).snapshot_id == d.name


def test_new_pulls_into_skill_data_and_links_the_news_index(roots, monkeypatch):
    _refresh(roots / "skill")
    monkeypatch.setattr(S, "take", lambda root, say=None, **kw: _write_snapshot(Path(root).parent, NOW + timedelta(hours=3)))
    snap = cli.get_snapshot("new")
    assert snap.snapshot_id == "20261220T203000Z" and Path(snap.news["index"]).is_file()


def test_the_pack_and_both_backends_search_the_snapshots_own_news_index(tmp_path, monkeypatch):
    from implied.method.harness import judge, local
    from implied.method.runners import local_tools
    _refresh(tmp_path)
    snap = S.load(S.latest(tmp_path / "snapshots"))
    seen = []

    def search(self, q, as_of=None):
        seen.append(self.index)
        return [{"url": "https://n.example/a", "title": "A", "snippet": "A (n.example, first seen 2026-12-10T00:00:00Z)"}]
    monkeypatch.setattr(local_tools.NewsSearch, "__call__", search)
    pk = P.build_pack(snap, ticker="KXTESTCPI-27JAN-T3.0", news="gkg")
    assert seen == [snap.news["index"]] and pk["news"]["index"] == snap.news["index"]
    assert pk["news"]["covered_until"] == snap.news["covered_until"]
    j = local.OllamaJudge(model="m", enforce_search=True)
    replies = [json.dumps({"queries": ["a b", "c d"]}), json.dumps({"items": [], "summary": "s"})]
    monkeypatch.setattr(j, "_chat", lambda *a, **k: {"message": {"content": replies.pop(0)}})
    monkeypatch.setattr(local, "ollama_ps", lambda host: [])
    (tmp_path / "run").mkdir()
    local.run_local_judgement(j, pk, P.model_view(pk), tmp_path / "run", "2026-12-20T18:00:00Z")
    assert set(seen) == {snap.news["index"]} and len(seen) == 3
    c = judge.ClaudeJudge(exe=[sys.executable, "-c", "print()"])
    c.run("p", tmp_path / "c", news="gkg", mode="hidden_price", as_of=pk["as_of"], news_index=pk["news"]["index"])
    assert json.loads((tmp_path / "c" / "run_file.json").read_text())["news_index"] == snap.news["index"]


def test_a_benchmark_snapshot_keeps_the_frozen_news_index():
    pk = P.build_pack(_ladder_snapshot(), ticker="KXTESTCPI-27JAN-T3.0", news="none")
    assert pk["news"]["index"] == (None if P.NEWS_INDEX == P.NO_NEWS else P.NEWS_INDEX)  # no index on this computer: none is read


def test_every_report_prints_the_snapshot_date(tmp_path):
    from implied.method.harness.assemble import finish
    _refresh(tmp_path)
    snap = S.load(S.latest(tmp_path / "snapshots"))
    pk = P.build_pack(snap, ticker="KXTESTCPI-27JAN-T3.0", news="none")
    pk["news"]["source"] = "gkg"
    res = finish(pk, {"items": [], "summary": "s"}, runner_id="t", model="t")
    h = page.render_page(res["record"], {"target": pk["_target"]}, pk)
    assert "Prices from the snapshot of 2026-12-20 17:30 UTC" in h
    assert "news index to 2026-12-20 14:00 UTC" in h
    h = page.render_page(res["record"], {}, {})  # an old folder without a pack still shows the as_of date
    assert "Prices from the snapshot of 2026-12-20 17:30 UTC" in h


def test_prepare_prints_the_snapshot_date(roots, capsys):
    d = _write_snapshot(roots / "skill", NOW)
    assert cli.main_forecast(["--ticker", "KXTESTCPI-27JAN-T3.0", "--harness", "v0.3", "--stage", "prepare", "--out", str(roots / "o")]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["snapshot"]["id"] == d.name and out["snapshot"]["as_of"] == "2026-12-20T17:30:00Z"
    assert out["snapshot"]["age_hours"] is not None


# ------------------------------------------------------------------ the PowerShell script
PS1 = Path(__file__).resolve().parents[2] / "scripts" / "skill" / "refresh_skill_data.ps1"


def test_the_script_registers_nothing_and_touches_no_pilot_path():
    text = PS1.read_text(encoding="utf-8")
    code = "\n".join(x.split("#")[0] for x in text.splitlines())
    assert not re.search(r"schtasks|Register-ScheduledTask|Start-ScheduledTask|Stop-Process|Remove-Item", code, re.I)
    assert not re.search(r"launch74|ccnews|pilot_plans|pilot_logs", code, re.I)
    text.encode("ascii")  # PowerShell 5.1 reads a BOM-less file as ANSI


@pytest.mark.skipif(sys.platform != "win32", reason="PowerShell 5.1")
def test_the_script_dry_run_works(tmp_path):
    p = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(PS1), "-DryRun", "-Root",
                        str(tmp_path / "s"), "-Python", sys.executable], capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stdout + p.stderr
    assert '"dry_run": true' in p.stdout and not (tmp_path / "s" / "snapshots").exists()


def test_no_test_can_reach_the_live_skill_data_folder(tmp_path_factory):
    assert K.DEFAULT_ROOT != REAL_ROOT and K.DEFAULT_ROOT.is_relative_to(tmp_path_factory.getbasetemp())
    assert os.environ["IMPLIED_SKILL_DATA"] == str(K.DEFAULT_ROOT)
