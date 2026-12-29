"""SQLite index over the downloaded GKG files: a docs table plus an FTS5 table used only to find candidates.

* ``first_seen`` (unix seconds) is the GKG FILE STAMP, i.e. GDELT's processing slot. Page dates are never used.
* Resumable: ``files`` records every indexed file with its SHA-256; rerunning indexes only new files. A file whose
  bytes no longer match the manifest hash is refused.
* Ranking is not done by FTS5 (its IDF would see post-as-of documents): see ``search.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from . import config as C
from . import manifest as M
from .gkg import read_zip_bytes, url_date
from .plan import parse_stamp
from .textnorm import tokens

SCHEMA = """
CREATE TABLE IF NOT EXISTS docs (
  id INTEGER PRIMARY KEY, url TEXT UNIQUE, domain TEXT, title TEXT, first_seen INTEGER NOT NULL, stamp TEXT,
  title_t TEXT, ents_t TEXT, url_t TEXT, dl INTEGER, mentioned_dates TEXT, url_date TEXT, translated INTEGER);
CREATE INDEX IF NOT EXISTS docs_first_seen ON docs(first_seen);
CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(title_t, ents_t, url_t, content='', tokenize='unicode61');
CREATE TABLE IF NOT EXISTS files (
  name TEXT PRIMARY KEY, stamp TEXT, sha256 TEXT, n_rows INTEGER, n_new INTEGER, n_bad_date INTEGER, indexed_at TEXT);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


def connect(path: Path, *, readonly: bool = False) -> sqlite3.Connection:
    if readonly:
        return sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro", uri=True)
    con = sqlite3.connect(str(path))
    con.executescript(SCHEMA)
    return con


def stamp_to_unix(stamp: str) -> int:
    return int(parse_stamp(stamp).timestamp())


def index_file(con: sqlite3.Connection, name: str, stamp: str, data: bytes, sha: str) -> tuple[int, int, int]:
    """Index one GKG zip (bytes). Returns (rows read, rows new, rows dropped for a DATE later than the stamp)."""
    fs = stamp_to_unix(stamp)
    n_rows = n_new = n_bad = 0
    cur = con.cursor()
    for r in read_zip_bytes(data):
        n_rows += 1
        if len(r.date) >= 14 and r.date[:14] > stamp[:14]:  # a row claiming to be processed after its own file
            n_bad += 1
            continue
        title_t = " ".join(tokens(r.title))
        ents_t = " ".join(tokens(r.persons.replace(";", " ") + " " + r.orgs.replace(";", " ")))
        slug = r.url.split("://", 1)[-1].split("/", 1)[-1]
        url_t = " ".join(tokens(slug.replace("-", " ").replace("_", " ").replace("/", " ")))
        dl = len(title_t.split()) + len(ents_t.split()) + len(url_t.split())
        cur.execute("INSERT OR IGNORE INTO docs(url, domain, title, first_seen, stamp, title_t, ents_t, url_t, dl, "
                    "mentioned_dates, url_date, translated) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (r.url, r.domain, r.title, fs, stamp, title_t, ents_t, url_t, dl, r.mentioned_dates[:400],
                     url_date(r.url), int(r.translated)))
        if cur.rowcount:
            n_new += 1
            cur.execute("INSERT INTO fts(rowid, title_t, ents_t, url_t) VALUES (?,?,?,?)",
                        (cur.lastrowid, title_t, ents_t, url_t))
    cur.execute("INSERT OR REPLACE INTO files VALUES (?,?,?,?,?,?,?)",
                (name, stamp, sha, n_rows, n_new, n_bad, datetime.now(C.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")))
    con.commit()
    return n_rows, n_new, n_bad


def build(root: Path, index_path: Optional[Path] = None, *, max_files: Optional[int] = None, log=print,
          manifest_path: Optional[Path] = None) -> dict:
    """Index every manifest file with status ok that is not yet in the index. Safe to rerun."""
    root = Path(root)
    index_path = Path(index_path) if index_path else root / "index.sqlite"
    recs = M.load(Path(manifest_path) if manifest_path else root / "manifest.jsonl")
    con = connect(index_path)
    done = {r[0] for r in con.execute("SELECT name FROM files")}
    todo = sorted((r for r in recs.values() if r["status"] == "ok" and r["name"] not in done),
                  key=lambda r: r["stamp"])
    t0, n_done, refused = time.time(), 0, []
    for r in todo:
        if max_files is not None and n_done >= max_files:
            break
        p = root / "gkg" / r["stamp"][:8] / r["name"]
        if not p.exists():
            refused.append((r["name"], "file missing"))
            continue
        data = p.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        if sha != r["sha256"]:
            refused.append((r["name"], "sha256 differs from the manifest"))
            continue
        try:
            index_file(con, r["name"], r["stamp"], data, sha)
        except Exception as e:  # a corrupt zip: record and go on
            con.rollback()
            refused.append((r["name"], f"{type(e).__name__}: {e}"))
            continue
        n_done += 1
        if n_done % 200 == 0:
            log(f"indexed {n_done}/{len(todo)} files in {time.time() - t0:.0f}s")
    n_docs = con.execute("SELECT count(*) FROM docs").fetchone()[0]
    n_files = con.execute("SELECT count(*) FROM files").fetchone()[0]
    lo, hi = con.execute("SELECT min(first_seen), max(first_seen) FROM docs").fetchone()
    con.execute("INSERT OR REPLACE INTO meta VALUES ('built_at', ?)", (datetime.now(C.UTC).isoformat(),))
    con.commit()
    con.close()
    return {"index": str(index_path), "files_indexed_total": n_files, "files_indexed_now": n_done,
            "files_pending": len(todo) - n_done - len(refused), "refused": refused, "n_docs": n_docs,
            "first_seen_min": lo, "first_seen_max": hi}


def cli_main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m implied.news build-index")
    ap.add_argument("--root", default=str(C.ROOT))
    ap.add_argument("--index", default=None)
    ap.add_argument("--max-files", type=int, default=None)
    a = ap.parse_args(argv)
    out = build(Path(a.root), Path(a.index) if a.index else None, max_files=a.max_files)
    print(json.dumps(out, indent=1))
    return 1 if out["refused"] else 0
