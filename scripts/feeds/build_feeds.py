"""F1 step 3: download the reference series and build ``feeds.db``.

    python -I scripts/feeds/build_feeds.py fetch            # network -> E:/priced-in-pc/feeds_raw
    python -I scripts/feeds/build_feeds.py build            # feeds_raw -> E:/priced-in-pc/feeds.db (offline)

Raw files are cut to the sealed window before they are written; ``manifest.json`` records the URL, fetch time and
SHA-256 of each. ``fetch`` skips series already in the manifest (``--only`` refetches by adapter or series id).
``build`` refuses to overwrite a database without ``--replace``. Only ``feeds_raw`` and ``feeds.db`` are written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from implied.feeds import sources  # noqa: E402
from implied.feeds.classify import MAPPING_PATH, load_mapping  # noqa: E402
from implied.feeds.store import SEAL, FeedRow, FeedStore, iso_utc  # noqa: E402

DEFAULT_RAW = r"E:\priced-in-pc\feeds_raw"
DEFAULT_DB = r"E:\priced-in-pc\feeds.db"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def series_plan(mapping: dict) -> list[dict]:
    """Every series to build: the registry, plus the transforms it declares."""
    out = []
    for series_id, s in mapping["series"].items():
        base = {"series_id": series_id, "adapter": s["adapter"], "code": s["code"], "tz": s["tz"], "unit": s["unit"],
                "transform": None, "lag_days": s.get("publication_lag_days")}
        out.append(base)
        for kind in s.get("derive", ()):
            unit = {"yoy12": "percent, 12 months", "yoy4": "percent, 4 quarters", "mom": "percent, 1 month",
                    "diff": f"{s['unit']}, 1-month change"}[kind]
            out.append({**base, "series_id": f"{series_id}:{kind}", "unit": unit, "transform": kind})
    return out


def read_manifest(raw: Path) -> dict:
    path = raw / "manifest.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"seal": SEAL, "files": {}, "failed": {}}


def write_manifest(raw: Path, manifest: dict) -> None:
    tmp = raw / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, raw / "manifest.json")
    lines = [f"{e['sha256']}  {name}" for name, e in sorted(manifest["files"].items())]
    (raw / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def fetch(raw: Path, only: list[str]) -> int:
    raw.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest(raw)
    jobs = {}
    for s in series_plan(load_mapping()):
        key = f"{s['adapter']}:{sources.raw_code(s['adapter'], s['code'])}"
        jobs.setdefault(key, (s, set()))[1].add(s["series_id"])
    have = {f"{e['adapter']}:{e['code']}" for e in manifest["files"].values()}
    failed = 0
    for key, (s, ids) in jobs.items():
        wanted = bool(only) and any(o in (s["adapter"], key) or o in ids for o in only)
        if (only and not wanted) or (not only and key in have):
            continue
        try:
            files = sources.fetch_adapter(s["adapter"], s["code"], s["tz"])
        except Exception as error:  # report and go on: one dead source must not stop the others
            manifest["failed"][key] = f"{type(error).__name__}: {str(error)[:200]}"
            print(f"FAILED {key}: {manifest['failed'][key]}", flush=True)
            failed += 1
            write_manifest(raw, manifest)
            continue
        for name in [n for n, e in manifest["files"].items() if f"{e['adapter']}:{e['code']}" == key]:
            del manifest["files"][name]
        stamp = iso_utc(datetime.now(timezone.utc))
        for f in files:
            (raw / f.name).write_bytes(f.data)
            manifest["files"][f.name] = {"adapter": f.adapter, "code": f.code, "url": f.url, "fetched_at_utc": stamp,
                                         "sha256": sha256(f.data), "bytes": len(f.data), "rows_cut_by_seal": f.rows_cut,
                                         "original_response_sha256": f.original_sha256}
        manifest["failed"].pop(key, None)
        write_manifest(raw, manifest)
        print(f"ok {key}: {len(files)} files, {sum(f.rows_cut for f in files)} rows cut", flush=True)
    return failed


def load_files(raw: Path, manifest: dict, adapter: str, code: str) -> list[sources.RawFile]:
    out = []
    for name, e in sorted(manifest["files"].items()):
        if e["adapter"] == adapter and e["code"] == code:
            data = (raw / name).read_bytes()
            if sha256(data) != e["sha256"]:
                raise ValueError(f"{name}: SHA-256 differs from the manifest")
            out.append(sources.RawFile(name, adapter, code, e["url"], data))
    return out


def build(raw: Path, db: Path, replace: bool) -> None:
    mapping, manifest = load_mapping(), read_manifest(raw)
    tmp = db.with_name(db.name + ".tmp")
    if db.exists() and not replace:
        raise SystemExit(f"{db} exists; pass --replace to rebuild it")
    tmp.unlink(missing_ok=True)
    store = FeedStore.create(tmp, {"mapping_version": mapping["version"],
                                   "mapping_sha256": sha256(MAPPING_PATH.read_bytes().replace(b"\r\n", b"\n")),
                                   "built_at_utc": iso_utc(datetime.now(timezone.utc))})
    missing = []
    for s in series_plan(mapping):
        code = sources.raw_code(s["adapter"], s["code"])
        files = load_files(raw, manifest, s["adapter"], code)
        if not files:
            missing.append(s["series_id"])
            continue
        by_name = {f.name: f for f in files}
        points = sources.rows_from_raw(s["adapter"], s["code"], s["tz"], files, s["transform"], s["lag_days"])
        store.add(FeedRow(s["series_id"], s["adapter"], by_name[p.raw_name].url, p.obs_date, p.value, s["unit"],
                          p.available_at_utc, p.vintage, manifest["files"][p.raw_name]["fetched_at_utc"],
                          manifest["files"][p.raw_name]["sha256"]) for p in points)
        if not points:
            missing.append(s["series_id"])
            continue
        print(f"{s['series_id']:34s} {len(points):6d} rows  obs {min(p.obs_date for p in points)} .. "
              f"{max(p.obs_date for p in points)}  last available {max(p.available_at_utc for p in points)}")
    total = store.conn.execute("SELECT COUNT(*), COUNT(DISTINCT series_id), MAX(available_at_utc) FROM feed_values")
    rows, n, last = total.fetchone()
    store.close()
    os.replace(tmp, db)
    print(f"\n{db}: {rows} rows, {n} series, latest available_at {last}")
    print(f"series with no rows: {missing or 'none'}")
    print(f"SHA-256 {sha256(db.read_bytes())}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["fetch", "build"])
    ap.add_argument("--raw", default=DEFAULT_RAW)
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--replace", action="store_true")
    args = ap.parse_args()
    raw, db = Path(args.raw), Path(args.db)
    if db.name.lower() in ("pm.db", "kalshi.db"):
        raise SystemExit("refusing to write a market database")
    if args.step == "fetch":
        raise SystemExit(1 if fetch(raw, args.only) else 0)
    build(raw, db, args.replace)


if __name__ == "__main__":
    main()
