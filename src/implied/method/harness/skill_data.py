"""Daily data for the /forecast skill: ``python -m implied.method skill-refresh [--dry-run]`` (WORKLIST_dec21b item 1).

Everything lives under ``skill_data`` (see ``home.py``; ``IMPLIED_SKILL_DATA`` moves it), apart from all pilot data:

    snapshots\\<YYYYMMDDTHHMMSSZ>\\   one Kalshi pull (``snapshot.take``) + ``news.json`` (which news index it uses, how far it goes)
    news\\gkg\\..., manifest.jsonl    the skill's own GDELT files (every second 15-minute slot), SHA-256 in the manifest
    news\\index-<start>.sqlite       ONE news index that grows by a day per refresh
    _old\\                           what the retention rule moved away (nothing is ever deleted)

* **Keep 3:** after a good pull the newest ``keep`` snapshot folders stay, older ones are moved to ``_old``.
* **One index, not one copy a day.** A search always filters on ``first_seen < as_of`` (and takes its BM25 statistics from those
  documents only), so an older snapshot gets the same hits from the grown index as on its own day. Copies would cost over 1 GB a
  day. When the index spans more than ``MAX_DAYS`` a new one starts with the last ``WINDOW_DAYS``; the old file moves to ``_old`` once no
  kept snapshot points at it.
* **Limits:** no download when ``skill_data`` has reached ``CAP_BYTES`` or E: has less than ``MIN_FREE_BYTES`` free (above the pilot's own
  150 GB floor, so the pilot goes first). Prices are still pulled; the result says ``ok: false`` and why.
* **Failures:** a failed news step keeps the last good index (``status: stale``); a failed pull moves nothing.
* **Polymarket** is not read: no live read before 2027-01-04 (D-85).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Optional, Sequence

from . import snapshot as S
from .home import project_path

__all__ = ["DEFAULT_ROOT", "refresh", "newest", "link_news", "main"]

DEFAULT_ROOT = Path(os.environ.get("IMPLIED_SKILL_DATA") or project_path("skill_data"))
KEEP = 3
WINDOW_DAYS, MAX_DAYS, STRIDE = 21, 45, 2  # STRIDE 2: every second 15-minute GDELT slot
CAP_BYTES = 30 * 10 ** 9
MIN_FREE_BYTES = 165 * 10 ** 9
LAG = timedelta(hours=2)  # GDELT may publish late
MEAN_SLOT_BYTES = 4_200_000  # measured on 1,925 files of December 2026 (dry-run estimate only)
INDEX_SHARE = 0.2  # index bytes per downloaded byte (measured: 1.58 GB for 8.0 GB)
USER_AGENT = "Mozilla/5.0 (compatible; daily-public-data/1.0)"
PILOT_PARTS = ("ccnews", "pilot_plans", "pilot_logs", "priced-in-launch74")
POLYMARKET = ("skipped: no live Polymarket read before 2027-01-04 (D-85); its reader is on branch method-v1-trainprep and is not "
              "wired in here")


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(p: Path, obj) -> None:
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, p)


def _read_json(p: Path) -> Optional[dict]:
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def _dir_size(root: Path) -> int:
    return sum(p.stat().st_size for p in Path(root).rglob("*") if p.is_file()) if Path(root).is_dir() else 0


def _free(p: Path) -> int:
    p = Path(p)
    while not p.exists() and p != p.parent:
        p = p.parent
    return shutil.disk_usage(p).free


def check_root(root) -> Path:
    root = Path(root)
    hit = [x for x in PILOT_PARTS if x in {p.lower() for p in root.parts}]
    if hit:
        raise ValueError(f"{root} is inside {hit[0]}: the skill never writes to pilot data")
    return root


def newest(root=None) -> Optional[Path]:
    """The newest complete skill snapshot folder, or None."""
    return S.latest(Path(root or DEFAULT_ROOT) / "snapshots")


# ------------------------------------------------------------------ network (tests replace both)
def http_get(url: str, timeout: float = 120.0) -> tuple:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, {k.lower(): v for k, v in r.headers.items()}, r.read()
    except urllib.error.HTTPError as e:
        return e.code, {k.lower(): v for k, v in (e.headers or {}).items()}, b""


def take_prices(root, now: Optional[int] = None, say: Callable = print) -> Path:
    """One public Kalshi pull into ``root`` (read-only, no key)."""
    from ...live.collect import Fetcher
    from ..bank.kalshi_live import KALSHI_PUBLIC_URL, MIN_INTERVAL_S
    return S.take(root, fetch=Fetcher(KALSHI_PUBLIC_URL, min_interval=MIN_INTERVAL_S, user_agent=USER_AGENT), now=now, say=say)


# ------------------------------------------------------------------ news
def _news_state(root: Path) -> Optional[dict]:
    return _read_json(root / "news" / "current.json")


def _news_plan(root: Path, now: datetime, window_days: int, max_days: int, stride: int) -> dict:
    """{"index", "start", "until", "plan"}: the whole slot plan of the index in use (or of the new one that has to start)."""
    from ...news.config import SLOT
    from ...news.refresh import floor_slot, refresh_plan
    eff = floor_slot(now - LAG)
    cur = _news_state(root)
    start = datetime.fromisoformat(cur["start"].replace("Z", "+00:00")) if cur else None
    if start is None or cur["stride"] != stride or eff - start > timedelta(days=max_days):
        start = (eff - timedelta(days=window_days)).replace(hour=0, minute=0)
    step = SLOT * stride
    until = start + step * ((eff - start) // step)  # whole steps only: covered_until never runs past the data
    return {"index": f"index-{start:%Y%m%d}-s{stride}.sqlite", "start": start, "until": until, "step": step,
            "plan": refresh_plan(start, until, stride)}


def update_news(root: Path, now: datetime, *, fetch: Callable, sleep: Callable, free_fn: Callable, window_days: int,
                max_days: int, stride: int, cap_bytes: int, log: Callable) -> dict:
    """Download the missing slots and add them to the index. Returns the news block of ``news.json`` (index path relative to
    ``root``) plus ``ok``. Never raises for a refusal or a network failure."""
    from ...news import index as I, manifest as M
    from ...news.download import Downloader
    from ...news.plan import parse_stamp
    from ...news.refresh import covered_until
    nd = root / "news"
    used, free = _dir_size(root), free_fn(root)
    if free < MIN_FREE_BYTES:
        return {"ok": False, "status": "refused_disk", "free_gb": round(free / 1e9, 1),
                "why": f"E: has under {MIN_FREE_BYTES / 1e9:.0f} GB free; the pilot needs the space first"}
    if used + 50_000_000 > cap_bytes:
        return {"ok": False, "status": "refused_cap", "used_gb": round(used / 1e9, 2), "cap_gb": cap_bytes / 1e9,
                "why": "skill_data has reached its size cap; move _old elsewhere or raise --cap-gb"}
    np = _news_plan(root, now, window_days, max_days, stride)
    nd.mkdir(parents=True, exist_ok=True)

    class _Quiet(Downloader):
        def log(self, msg: str) -> None:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(f"{_iso(datetime.now(timezone.utc))} {msg}\n")
            if msg.startswith(("progress", "cap", "disk", "network")):
                log(f"news: {msg}")

    man = nd / "manifest.jsonl"
    room = int((cap_bytes - used) / (1 + INDEX_SHARE))
    dl = _Quiet(nd, np["plan"], cap_bytes=M.total_bytes(M.load(man).values()) + room, min_free=MIN_FREE_BYTES, fetch=fetch,
                sleep=sleep, free_fn=free_fn, reserve=12_000_000).run()
    recs = M.load(man)
    cov = covered_until(np["plan"], recs, stride)
    if cov is None:
        return {"ok": False, "status": "no_data", "download": dl["status"], "why": "no slot could be downloaded"}
    mine = [r for r in recs.values() if r["status"] in ("ok", "missing") and np["start"] <= parse_stamp(r["stamp"]) < cov]
    part = nd / (np["index"] + ".manifest.jsonl")  # exactly the files this index may hold
    part.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in sorted(mine, key=lambda r: r["stamp"])), encoding="utf-8")
    res = I.build(nd, nd / np["index"], manifest_path=part, log=lambda m: log(f"news: {m}"))
    if res["refused"]:
        return {"ok": False, "status": "index_refused", "why": str(res["refused"][:3])}
    if res["n_docs"] and not (np["start"].timestamp() <= res["first_seen_min"] and res["first_seen_max"] < cov.timestamp()):
        return {"ok": False, "status": "index_check_failed", "why": "a document lies outside the covered range"}
    _write_json(nd / "current.json", {"index": np["index"], "start": _iso(np["start"]), "stride": stride,
                                      "covered_until": _iso(cov), "n_docs": res["n_docs"],
                                      "files_ok": sum(r["status"] == "ok" for r in mine),
                                      "files_missing": sum(r["status"] == "missing" for r in mine)})
    done = dl["status"] == "complete"
    return {"ok": done, "status": "fresh" if done else "stale", "download": dl["status"], "fetched": dl["fetched"],
            **({} if done else {"why": f"download ended with status {dl['status']}; the index holds what came before"}),
            **_news_block(root)}


def _news_block(root: Path) -> dict:
    cur = _news_state(root)
    if not cur:
        return {}
    return {"index": f"news/{cur['index']}", "covered_from": cur["start"], "covered_until": cur["covered_until"],
            "n_docs": cur["n_docs"], "files_ok": cur["files_ok"], "files_missing": cur["files_missing"],
            "minutes_between_files": 15 * cur["stride"]}


def link_news(folder, root=None, status: str = "stale") -> None:
    """Write ``news.json`` in a snapshot folder: the index in use now and how far it goes. Without an index nothing is written
    (the harness then falls back to its frozen index)."""
    b = _news_block(Path(root or DEFAULT_ROOT))
    if b:
        _write_json(Path(folder) / "news.json", {"status": status, **b})


# ------------------------------------------------------------------ retention
def _retire_plan(root: Path, keep: int, add: int = 0) -> list:
    d = root / "snapshots"
    ds = sorted(p for p in d.iterdir() if p.is_dir()) if d.is_dir() else []
    done = [p for p in ds if (p / "snapshot.json").is_file()]
    stay = set(done[max(0, len(done) + add - keep):])
    newest_done = done[-1].name if done else ""
    return [p for p in ds if p not in stay and (p in done or p.name < newest_done)]  # also an old half-finished pull


def retire(root: Path, keep: int, log: Callable) -> list:
    """Move (never delete) all but the newest ``keep`` snapshots, and a news index no kept snapshot uses, to ``_old``."""
    moved = []

    def move(p: Path, sub: str) -> None:
        dst = root / "_old" / sub / p.name
        if dst.exists():
            dst = dst.with_name(f"{p.name}.{int(time.time())}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.replace(p, dst)
        moved.append(str(dst.relative_to(root)))
        log(f"moved {p.relative_to(root)} -> {dst.relative_to(root)}")
    for p in _retire_plan(root, keep):
        move(p, "snapshots")
    used = {(_news_state(root) or {}).get("index")}
    for f in (root / "snapshots").glob("*/news.json"):
        used.add(Path((_read_json(f) or {}).get("index") or "").name)
    for p in sorted((root / "news").glob("index-*.sqlite")) if (root / "news").is_dir() else []:
        if p.name not in used:
            move(p, "news")
            side = p.with_name(p.name + ".manifest.jsonl")
            if side.exists():
                move(side, "news")
    return moved


# ------------------------------------------------------------------ the job
def refresh(root=None, *, now: Optional[datetime] = None, dry_run: bool = False, prices: bool = True, news: bool = True,
            keep: int = KEEP, cap_bytes: int = CAP_BYTES, window_days: int = WINDOW_DAYS, max_days: int = MAX_DAYS,
            stride: int = STRIDE, take: Callable = take_prices, fetch: Callable = http_get, sleep: Callable = time.sleep,
            free_fn: Callable = _free, pid_alive: Optional[Callable] = None, log: Optional[Callable] = None) -> dict:
    """Prices, then news, then the retention rule. ``ok`` is True only if every asked step worked."""
    root = check_root(root or DEFAULT_ROOT)
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    if keep < 1:
        raise ValueError("keep at least one snapshot")
    if dry_run:
        np = _news_plan(root, now, window_days, max_days, stride)
        from ...news import manifest as M
        have = M.final_names(M.load(root / "news" / "manifest.jsonl").values())
        todo = sum(1 for p in np["plan"] if p.name not in have)
        return {"dry_run": True, "ok": True, "root": str(root), "plan": {
            "pull_prices": prices, "news_index": np["index"], "news_files_to_fetch": todo if news else 0,
            "news_download_gb_estimate": round(todo * MEAN_SLOT_BYTES / 1e9, 2) if news else 0,
            "snapshots_to_move_to_old": [p.name for p in _retire_plan(root, keep, add=1 if prices else 0)]},
            "used_gb": round(_dir_size(root) / 1e9, 2), "cap_gb": cap_bytes / 1e9, "free_gb": round(free_fn(root) / 1e9, 1),
            "polymarket": POLYMARKET}
    root.mkdir(parents=True, exist_ok=True)

    def say(m: str) -> None:
        with open(root / "refresh.log", "a", encoding="utf-8") as f:
            f.write(f"{_iso(datetime.now(timezone.utc))} {m}\n")
        (log or print)(m)
    if pid_alive is None:
        from ...news.download import pid_alive
    lock = root / "refresh.lock"
    if lock.exists():
        try:
            pid = int(lock.read_text(encoding="utf-8").split()[0])
        except (ValueError, IndexError):
            pid = 0
        if pid and pid_alive(pid):
            return {"ok": False, "status": "locked", "pid": pid}
    lock.write_text(f"{os.getpid()} {_iso(now)}\n", encoding="utf-8")
    out: dict = {"ok": True, "status": "done", "root": str(root), "started_at": _iso(now), "polymarket": POLYMARKET}
    try:
        folder = None
        if prices:
            try:
                folder = Path(take(root / "snapshots", now=int(now.timestamp()), say=say))
                link_news(folder, root)  # a forecast made while the news step runs uses yesterday's index
                meta = _read_json(folder / "snapshot.json")
                out["prices"] = {"ok": True, "snapshot": folder.name, "n_rows": meta.get("n_rows"), "seconds": meta.get("seconds")}
            except Exception as e:  # noqa: BLE001 - reported; the news step still runs
                out["prices"] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}
            say(f"prices: {out['prices']}")
        if news:
            try:
                out["news"] = update_news(root, now, fetch=fetch, sleep=sleep, free_fn=free_fn, window_days=window_days,
                                          max_days=max_days, stride=stride, cap_bytes=cap_bytes, log=say)
            except Exception as e:  # noqa: BLE001 - reported; the prices stay usable with the last good index
                out["news"] = {"ok": False, "status": "error", "why": f"{type(e).__name__}: {str(e)[:300]}"}
            say(f"news: {out['news']}")
        if folder is not None:
            link_news(folder, root, status="fresh" if news and out["news"]["ok"] else "stale")
            out["moved_to_old"] = retire(root, keep, say)
        out["ok"] = all(out[k]["ok"] for k in ("prices", "news") if k in out)
        out["used_gb"] = round(_dir_size(root) / 1e9, 2)
    finally:
        lock.unlink(missing_ok=True)
    say(f"end: ok={out['ok']} used {out.get('used_gb')} GB")
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m implied.method skill-refresh", description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=None, help=f"default {DEFAULT_ROOT}")
    ap.add_argument("--dry-run", action="store_true", help="show the plan; no network, nothing written")
    ap.add_argument("--no-news", action="store_true")
    ap.add_argument("--no-prices", action="store_true")
    ap.add_argument("--keep", type=int, default=KEEP)
    ap.add_argument("--cap-gb", type=float, default=CAP_BYTES / 1e9)
    a = ap.parse_args(argv)
    out = refresh(a.root, dry_run=a.dry_run, prices=not a.no_prices, news=not a.no_news, keep=a.keep,
                  cap_bytes=int(a.cap_gb * 1e9))
    print(json.dumps(out, indent=1))
    return 0 if out["ok"] else (3 if out.get("status") == "locked" else 1)
