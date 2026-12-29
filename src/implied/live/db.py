"""live.db: immutable snapshots, targets, clue labels, the hash-chained forecast log, resolutions.

Every table is insert-only: BEFORE UPDATE / BEFORE DELETE triggers abort. The triggers stop accidents; the hash chain
of ``forecast_log`` (each row holds the SHA-256 of the previous row) is what shows a deliberate edit (a dropped trigger,
a rewritten file): ``verify_chain`` recomputes it from the first row.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

GENESIS = "0" * 64

SCHEMA = """
CREATE TABLE IF NOT EXISTS snapshots (
    snapshot_id TEXT PRIMARY KEY, created_utc TEXT NOT NULL, as_of INTEGER NOT NULL, venues TEXT NOT NULL,
    raw_manifest TEXT NOT NULL, manifest_sha256 TEXT NOT NULL, n_markets INTEGER NOT NULL, code_version TEXT);
CREATE TABLE IF NOT EXISTS snapshot_markets (
    snapshot_id TEXT NOT NULL, market_id TEXT NOT NULL, venue TEXT NOT NULL, event_id TEXT, series_id TEXT,
    title TEXT, rules TEXT, category TEXT, open_time INTEGER, close_time INTEGER, expiry_time INTEGER,
    price REAL, bid REAL, ask REAL, last_price REAL, volume REAL, token_id TEXT, raw TEXT,
    PRIMARY KEY (snapshot_id, market_id));
CREATE TABLE IF NOT EXISTS targets (
    snapshot_id TEXT NOT NULL, market_id TEXT NOT NULL, venue TEXT NOT NULL, event_id TEXT, rank INTEGER NOT NULL,
    deadline TEXT, deadline_source TEXT, price REAL, volume REAL, stratum TEXT, hidden_event INTEGER,
    PRIMARY KEY (snapshot_id, market_id));
CREATE TABLE IF NOT EXISTS clues (
    snapshot_id TEXT NOT NULL, target_id TEXT NOT NULL, candidate_id TEXT NOT NULL, same_event INTEGER,
    similarity REAL, price REAL, status TEXT NOT NULL, strength TEXT, source TEXT,
    PRIMARY KEY (snapshot_id, target_id, candidate_id));
CREATE TABLE IF NOT EXISTS forecast_log (
    seq INTEGER PRIMARY KEY, snapshot_id TEXT NOT NULL, snapshot_sha256 TEXT NOT NULL, venue TEXT NOT NULL,
    market_id TEXT NOT NULL, as_of INTEGER NOT NULL, as_of_utc TEXT NOT NULL, horizon_days REAL NOT NULL,
    arm TEXT NOT NULL, arm_version TEXT NOT NULL, p REAL NOT NULL, fallback INTEGER NOT NULL, provenance TEXT,
    created_at TEXT NOT NULL, prev_hash TEXT NOT NULL, row_hash TEXT NOT NULL UNIQUE,
    UNIQUE (snapshot_id, market_id, arm, arm_version));
CREATE TABLE IF NOT EXISTS resolutions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, snapshot_id TEXT NOT NULL, market_id TEXT NOT NULL, kind TEXT NOT NULL,
    value REAL, observed_utc TEXT NOT NULL, due_utc TEXT, source TEXT, source_sha256 TEXT,
    UNIQUE (snapshot_id, market_id, kind));
CREATE TABLE IF NOT EXISTS chain_heads (
    day TEXT NOT NULL, seq INTEGER NOT NULL, head TEXT NOT NULL, written_utc TEXT NOT NULL, PRIMARY KEY (day, seq));
"""
TABLES = ("snapshots", "snapshot_markets", "targets", "clues", "forecast_log", "resolutions", "chain_heads")
ROW_FIELDS = ("seq", "snapshot_id", "snapshot_sha256", "venue", "market_id", "as_of", "as_of_utc", "horizon_days",
              "arm", "arm_version", "p", "fallback", "provenance", "created_at")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest().upper()


def row_hash(prev_hash: str, row: dict, fields: Optional[tuple] = None) -> str:
    """SHA-256 over the previous hash and the canonical JSON of the row's own fields (no hash fields).
    ``fields`` defaults to the forecast log's ``ROW_FIELDS``; other chains (``implied.method.chain``) name their own."""
    body = json.dumps({k: row[k] for k in (ROW_FIELDS if fields is None else fields)}, sort_keys=True,
                      ensure_ascii=False, separators=(",", ":"))
    return sha256_text(f"{prev_hash}|{body}")


def connect(path) -> sqlite3.Connection:
    con = sqlite3.connect(str(path), timeout=60)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    for t in TABLES:
        for op in ("UPDATE", "DELETE"):
            con.execute(f"CREATE TRIGGER IF NOT EXISTS {t}_no_{op.lower()} BEFORE {op} ON {t} "
                        f"BEGIN SELECT RAISE(ABORT, '{t} is append-only'); END")
    con.commit()
    return con


def connect_readonly(path) -> sqlite3.Connection:
    con = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


# ------------------------------------------------------------------ snapshots
def write_snapshot(con, snap: dict, markets: Iterable[dict]) -> None:
    """Insert one snapshot and its markets in one transaction. A snapshot id that exists is an error (never updated)."""
    markets = list(markets)
    if con.execute("SELECT 1 FROM snapshots WHERE snapshot_id = ?", (snap["snapshot_id"],)).fetchone():
        raise ValueError(f"snapshot {snap['snapshot_id']} exists; snapshots are immutable")
    with con:
        con.execute("INSERT INTO snapshots VALUES (:snapshot_id,:created_utc,:as_of,:venues,:raw_manifest,"
                    ":manifest_sha256,:n_markets,:code_version)", {**snap, "n_markets": len(markets)})
        cols = ("snapshot_id", "market_id", "venue", "event_id", "series_id", "title", "rules", "category", "open_time",
                "close_time", "expiry_time", "price", "bid", "ask", "last_price", "volume", "token_id", "raw")
        con.executemany(f"INSERT INTO snapshot_markets ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                        [[m.get(c) if c != "snapshot_id" else snap["snapshot_id"] for c in cols] for m in markets])


def snapshot_row(con, snapshot_id: str) -> dict:
    r = con.execute("SELECT * FROM snapshots WHERE snapshot_id = ?", (snapshot_id,)).fetchone()
    if r is None:
        raise KeyError(snapshot_id)
    return dict(r)


def snapshot_markets(con, snapshot_id: str) -> list:
    return [dict(r) for r in con.execute("SELECT * FROM snapshot_markets WHERE snapshot_id = ? ORDER BY market_id",
                                         (snapshot_id,))]


# ------------------------------------------------------------------ the chain
def chain_head(con) -> tuple:
    """(seq, row_hash) of the last row, or (0, GENESIS)."""
    r = con.execute("SELECT seq, row_hash FROM forecast_log ORDER BY seq DESC LIMIT 1").fetchone()
    return (r["seq"], r["row_hash"]) if r else (0, GENESIS)


def append_forecasts(con, rows: Iterable[dict], created_at: Optional[str] = None) -> list:
    """Append rows (dicts with the fields of ROW_FIELDS except seq and created_at) to the chain in one transaction.
    Returns the stored rows. A duplicate (snapshot, market, arm, arm version) is refused: a forecast is logged once."""
    created_at = created_at or utc_now().isoformat()
    out = []
    con.execute("BEGIN IMMEDIATE")
    try:
        seq, prev = chain_head(con)
        for r in rows:
            seq += 1
            row = {"provenance": None, "fallback": 0, **r, "seq": seq, "created_at": created_at}
            missing = [k for k in ROW_FIELDS if k not in row]
            if missing:
                raise ValueError(f"forecast row lacks {missing}")
            if not (0.0 < float(row["p"]) < 1.0):
                raise ValueError(f"p must lie in (0, 1), got {row['p']!r}")
            h = row_hash(prev, row)
            con.execute(f"INSERT INTO forecast_log ({','.join(ROW_FIELDS)},prev_hash,row_hash) VALUES "
                        f"({','.join('?' * (len(ROW_FIELDS) + 2))})", [row[k] for k in ROW_FIELDS] + [prev, h])
            out.append({**row, "prev_hash": prev, "row_hash": h})
            prev = h
        con.commit()
    except Exception:
        con.rollback()
        raise
    return out


def verify_chain(con) -> dict:
    """Recompute the chain from the first row. ``ok`` is False at the first break; ``broken_at`` names its seq."""
    prev, n, last = GENESIS, 0, 0
    for r in con.execute("SELECT * FROM forecast_log ORDER BY seq"):
        r = dict(r)
        n += 1
        if r["seq"] != last + 1:
            return {"ok": False, "rows": n, "broken_at": r["seq"], "why": f"seq jumps from {last} to {r['seq']}"}
        if r["prev_hash"] != prev:
            return {"ok": False, "rows": n, "broken_at": r["seq"], "why": "prev_hash does not match the previous row"}
        if row_hash(prev, r) != r["row_hash"]:
            return {"ok": False, "rows": n, "broken_at": r["seq"], "why": "row content does not match its hash"}
        prev, last = r["row_hash"], r["seq"]
    return {"ok": True, "rows": n, "head": prev, "seq": last}


def record_head(con, day: str) -> dict:
    seq, head = chain_head(con)
    with con:
        con.execute("INSERT OR IGNORE INTO chain_heads VALUES (?,?,?,?)", (day, seq, head, utc_now().isoformat()))
    return {"day": day, "seq": seq, "head": head}
