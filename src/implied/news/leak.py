"""Leak tests as code. ``python -m implied.news leakcheck`` runs them on the real corpus; tests run them on fixtures.

HARD checks (any failure -> exit 1):
  H1  no returned document has first_seen >= as_of (for every question, top-50);
  H2  every returned document's first_seen equals its manifest file's crawl stamp and the file's stamp < as_of;
  H3  provenance: a sample of returned URLs is found in the raw zip named by their stamp, whose SHA-256 equals the
      manifest;
  H4  canaries: terms that occur only in documents first seen AFTER an as-of are never returned for that as-of, and
      are returned for a later as-of (so the canary is live);
  H5  no indexed file has a stamp at/after 2026-12-01 (D-49); no row was dated after its own file (counted, dropped).
REVIEW checks (reported, not failures; Prompt 56 found every flag to be forward-scheduled metadata):
  R1  URL-path dates after the as-of day on documents first seen before as-of;
  R2  dates written in titles after the as-of day.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import zipfile
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

from . import config as C
from . import manifest as M
from .gkg import url_date
from .index import connect
from .plan import parse_stamp
from .search import AsOfLeak, parse_as_of, search, search_question
from .textnorm import tokens

D49_CUTOFF = datetime(2026, 12, 1, tzinfo=C.UTC)
_MONTHS = {m: i + 1 for i, m in enumerate("january february march april may june july august september october "
                                          "november december".split())}
_TITLE_DATE = re.compile(r"\b(" + "|".join(_MONTHS) + r")\.? (\d{1,2})(?:st|nd|rd|th)?,? (20\d\d)\b", re.I)
_ISO = re.compile(r"\b(20\d\d)-(\d\d)-(\d\d)\b")


def text_dates(text: str) -> list[date]:
    out = []
    for m in _TITLE_DATE.finditer(text):
        try:
            out.append(date(int(m.group(3)), _MONTHS[m.group(1).lower()], int(m.group(2))))
        except ValueError:
            pass
    for m in _ISO.finditer(text):
        try:
            out.append(date(int(m.group(1)), int(m.group(2)), int(m.group(3))))
        except ValueError:
            pass
    return out


def check_hits_before_asof(con, questions: list[dict], manifest: dict, k: int = 50) -> dict:
    """H1 + H2 over every question."""
    n_hits, bad_time, bad_manifest = 0, [], []
    for q in questions:
        as_of = parse_as_of(q["as_of"])
        try:
            hits = search_question(con, q["question"], as_of, k)
        except AsOfLeak as e:
            bad_time.append((q["qid"], str(e)))
            continue
        for h in hits:
            n_hits += 1
            row = con.execute("SELECT first_seen, stamp FROM docs WHERE id=?", (h.doc_id,)).fetchone()
            if row[0] >= as_of.timestamp():
                bad_time.append((q["qid"], h.url))
            rec = manifest.get(f"{row[1]}.gkg.csv.zip")
            if not rec or rec.get("status") != "ok" or rec["crawl_stamp"] != row[1] or parse_stamp(row[1]) >= as_of \
                    or int(parse_stamp(row[1]).timestamp()) != row[0]:
                bad_manifest.append((q["qid"], h.url))
    return {"n_questions": len(questions), "n_hits_checked": n_hits, "H1_crawl_ge_asof": bad_time[:20],
            "H1_count": len(bad_time), "H2_manifest_mismatch": bad_manifest[:20], "H2_count": len(bad_manifest)}


def check_provenance(con, root: Path, manifest: dict, n: int = 100, seed: int = 0, min_stamp: Optional[str] = None) -> dict:
    """H3: sampled documents are really inside the raw file their stamp names, and that file's hash is the manifest's."""
    rng = random.Random(seed)
    if min_stamp:  # restrict to documents of files at/after a stamp (the refreshed part of a snapshot)
        ids = [r[0] for r in con.execute("SELECT id FROM docs WHERE stamp >= ?", (min_stamp,))]
    else:
        ids = [r[0] for r in con.execute("SELECT id FROM docs")] if con.execute("SELECT count(*) FROM docs").fetchone()[0] < 50000 \
            else [r[0] for r in con.execute("SELECT id FROM docs WHERE id % 997 = 0")]
    sample = rng.sample(ids, min(n, len(ids)))
    bad, by_stamp = [], {}
    for i in sample:
        url, stamp = con.execute("SELECT url, stamp FROM docs WHERE id=?", (i,)).fetchone()
        by_stamp.setdefault(stamp, []).append(url)
    for stamp, urls in by_stamp.items():
        rec = manifest.get(f"{stamp}.gkg.csv.zip")
        p = Path(root) / "gkg" / stamp[:8] / f"{stamp}.gkg.csv.zip"
        if not rec or not p.exists():
            bad.append((stamp, "no file or manifest record"))
            continue
        data = p.read_bytes()
        if hashlib.sha256(data).hexdigest() != rec["sha256"]:
            bad.append((stamp, "sha256 differs from manifest"))
            continue
        with zipfile.ZipFile(p) as z:
            blob = b"".join(z.read(nm) for nm in z.namelist()).decode("utf-8", "replace")
        for u in urls:
            if u not in blob:
                bad.append((stamp, u))
    return {"H3_docs_checked": len(sample), "H3_files_checked": len(by_stamp), "H3_bad": bad[:20], "H3_count": len(bad)}


def make_canaries(con, as_of: datetime, window_days: int = C.WINDOW_DAYS, n: int = 5, min_df: int = 5) -> list[str]:
    """Title/entity terms that appear in >= min_df documents first seen in [as_of, as_of + window) and in NO document
    first seen before as_of: a question about them has its 'answer' only after as_of."""
    t0, t1 = int(as_of.timestamp()), int((as_of + timedelta(days=window_days)).timestamp())
    after, before = Counter(), set()
    for tt, et in con.execute("SELECT title_t, ents_t FROM docs WHERE first_seen >= ? AND first_seen < ?", (t0, t1)):
        after.update(set((tt + " " + et).split()))
    cands = [t for t, c in after.most_common() if c >= min_df and len(t) >= 5 and t.isalpha()]
    out = []
    for t in cands[:3000]:
        mt = '"' + t + '"'
        # the first earlier document is enough: counting them all took 0.4 s a word, up to 3,000 words per as-of
        if con.execute("SELECT 1 FROM fts CROSS JOIN docs ON docs.id = fts.rowid WHERE fts MATCH ? AND docs.first_seen < ? LIMIT 1",
                       (mt, t0)).fetchone() is None:
            out.append(t)
            if len(out) >= n:
                break
    return out


def check_canaries(con, as_of_dates: list[str], n_per_date: int = 5) -> dict:
    """H4."""
    leaks, dead, tested = [], [], 0
    for d in as_of_dates:
        as_of = parse_as_of(d)
        later = as_of + timedelta(days=C.WINDOW_DAYS)
        for t in make_canaries(con, as_of, n=n_per_date):
            tested += 1
            if search(con, t, as_of, 5):
                leaks.append((d, t))
            if not search(con, t, later, 5):
                dead.append((d, t))
    return {"H4_canaries_tested": tested, "H4_leaks": leaks[:20], "H4_leak_count": len(leaks),
            "H4_canary_not_live": len(dead)}


def check_corpus_dates(con) -> dict:
    """H5."""
    lo, hi = con.execute("SELECT min(first_seen), max(first_seen) FROM docs").fetchone()
    late = con.execute("SELECT count(*) FROM docs WHERE first_seen >= ?", (int(D49_CUTOFF.timestamp()),)).fetchone()[0]
    bad_date = con.execute("SELECT coalesce(sum(n_bad_date),0), count(*) FROM files").fetchone()
    return {"H5_docs_on_or_after_2026_12_01": late, "H5_rows_dated_after_own_file_dropped": bad_date[0],
            "H5_files": bad_date[1], "first_seen_min": lo, "first_seen_max": hi}


def review_scans(con, questions: list[dict], k: int = 10) -> dict:
    """R1/R2 on the documents the coverage rule would see."""
    flags_url, flags_title, same_day, n = [], [], 0, 0
    for q in questions:
        as_of = parse_as_of(q["as_of"])
        day = as_of.date()
        for h in search_question(con, q["question"], as_of, k):
            n += 1
            ud = url_date(h.url)
            if ud:
                d = date.fromisoformat(ud)
                if d > day:
                    flags_url.append((q["qid"], h.url, ud))
                elif d == day:
                    same_day += 1
            for d in text_dates(h.title):
                if d > day:
                    flags_title.append((q["qid"], h.url, d.isoformat()))
                    break
    return {"R_docs_scanned": n, "R1_url_date_after_asof_day": len(flags_url), "R1_examples": flags_url[:10],
            "R1_url_date_same_day_benign_timezone": same_day, "R2_title_date_after_asof_day": len(flags_title),
            "R2_examples": flags_title[:10]}


def run_all(root: Path, questions_path: Path, index_path: Path, n_canary_dates: int = 20) -> dict:
    qs = json.loads(Path(questions_path).read_text(encoding="utf-8"))["questions"]
    manifest = M.load(Path(root) / "manifest.jsonl")
    con = connect(index_path, readonly=True)
    dates = sorted({q["as_of"] for q in qs})
    pick = random.Random(0).sample(dates, min(n_canary_dates, len(dates)))
    out = {}
    out.update(check_hits_before_asof(con, qs, manifest))
    out.update(check_provenance(con, root, manifest))
    out.update(check_canaries(con, sorted(pick)))
    out.update(check_corpus_dates(con))
    out.update(review_scans(con, qs))
    con.close()
    out["HARD_PASS"] = (out["H1_count"] == 0 and out["H2_count"] == 0 and out["H3_count"] == 0
                        and out["H4_leak_count"] == 0 and out["H5_docs_on_or_after_2026_12_01"] == 0)
    return out


def cli_main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m implied.news leakcheck")
    ap.add_argument("--root", default=str(C.ROOT))
    ap.add_argument("--questions", default=str(C.EVAL_DIR / "questions.json"))
    ap.add_argument("--index", default=None)
    ap.add_argument('--snapshot', help='registered snapshot to audit')
    ap.add_argument("--label", default="PARTIAL")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    root = Path(a.root)
    if a.snapshot and a.index:
        ap.error('--snapshot and --index are mutually exclusive')
    if a.snapshot and a.snapshot != C.FROZEN_SNAPSHOT_ID:
        from contextlib import closing

        from .refresh import refresh_leak_check
        from .snapshot import index_path, meta_path, sha256_file, snapshot_meta

        meta = snapshot_meta(a.snapshot, root, verify=True)
        manifest_path = meta_path(a.snapshot, root).with_name('manifest.jsonl')
        if sha256_file(manifest_path) != meta['manifest_sha256']:
            raise ValueError(f'snapshot {a.snapshot} manifest differs from its registry entry')
        with closing(connect(index_path(a.snapshot, root), readonly=True)) as con:
            res = refresh_leak_check(con, M.load(manifest_path), root, parse_as_of(meta['covered_from']),
                                     parse_as_of(meta['covered_until']))
        res.update(snapshot_id=meta['snapshot_id'], index_sha256=meta['index_sha256'])
    else:
        res = run_all(root, Path(a.questions), Path(a.index) if a.index else root / "index.sqlite")
    res["label"] = a.label
    out = Path(a.out) if a.out else C.EVAL_DIR / f"leakcheck_{a.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=str) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=1, default=str))
    return 0 if res["HARD_PASS"] else 1
