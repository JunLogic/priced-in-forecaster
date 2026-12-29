"""Tiny synthetic GKG fixtures for the news tests. No network, no E:\\ data."""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path


def gkg_line(rec: str, date: str, url: str, title: str, persons: str = "", orgs: str = "", domain: str = "example.com",
             dates: str = "") -> str:
    f = [""] * 27
    f[0], f[1], f[2], f[3], f[4] = rec, date, "1", domain, url
    f[11], f[13], f[16] = persons, orgs, dates
    f[26] = f"<PAGE_LINKS>x</PAGE_LINKS><PAGE_TITLE>{title}</PAGE_TITLE>"
    return "\t".join(f)


def gkg_zip(stamp: str, rows: list[dict]) -> bytes:
    lines = [gkg_line(f"{stamp}-{i}", r.get("date", stamp), r["url"], r["title"], r.get("persons", ""),
                      r.get("orgs", ""), dates=r.get("dates", "")) for i, r in enumerate(rows)]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{stamp}.gkg.csv", "\n".join(lines) + "\n")
    return buf.getvalue()


def make_corpus(root: Path, files: dict[str, list[dict]]) -> None:
    """Write zips under root/gkg and a manifest with correct hashes."""
    Path(root).mkdir(parents=True, exist_ok=True)
    mpath = Path(root) / "manifest.jsonl"
    with open(mpath, "w", encoding="utf-8") as m:
        for stamp, rows in sorted(files.items()):
            data = gkg_zip(stamp, rows)
            p = Path(root) / "gkg" / stamp[:8] / f"{stamp}.gkg.csv.zip"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            m.write(json.dumps({"name": p.name, "stamp": stamp, "crawl_stamp": stamp, "url": "u", "status": "ok",
                                "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                                "fetched_at": "2026-12-11T00:00:00Z", "http_status": 200}) + "\n")


FILES = {
    "20260301000000": [
        {"url": "https://a.com/2026/02/28/senate-confirms-clayton", "title": "Senate hearing for Clayton nomination",
         "persons": "jay clayton", "orgs": "senate"},
        {"url": "https://b.com/markets/oil-slides", "title": "Oil prices slide on weak demand", "orgs": "opec"},
    ],
    "20260301120000": [
        {"url": "https://a.com/clayton-vote", "title": "Clayton nomination vote scheduled", "persons": "jay clayton",
         "dates": "20260310000000"},
        {"url": "https://c.com/mystery", "title": "Mystery company announces upcoming launch"},
    ],
    "20260302120000": [
        {"url": "https://a.com/zorblax-2", "title": "Zorblax launch event draws crowds", "orgs": "zorblax"},
        {"url": "https://a.com/zorblax-3", "title": "Zorblax shares jump after launch"},
        {"url": "https://a.com/zorblax-4", "title": "Zorblax launch review"},
        {"url": "https://a.com/zorblax-5", "title": "Zorblax launch sells out"},
        {"url": "https://a.com/zorblax-6", "title": "Zorblax launch: what next"},
    ],
}
