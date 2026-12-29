"""Adds headlines to finished rows.

    python -m implied.outcomes.news --data E:/priced-in-pc/model_data/outcome-v1 --time 50     # how long would it take?
    python -m implied.outcomes.news --data E:/priced-in-pc/model_data/outcome-v1               # the whole run; start it again to go on

It reads ``rows_*.jsonl`` and writes ``with_headlines/rows_*.jsonl``: the same rows in the same order, with the headline part filled in. So
it cannot choose rows. The answers and market prices are copied there byte for byte and listed in the new manifest, so
``with_headlines`` is a complete dataset folder on its own (the locked test files are copied, never parsed). Every search result is appended to ``news_cache.jsonl`` at once; a stopped run goes on from there.

A headline counts if it was first seen strictly before ``as_of`` and in the 30 days before it, and passes ``relevance-v2``. Search and
rarity are computed inside those 30 days, so nothing later can change a score.
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import sqlite3
import time
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Optional, Sequence
from urllib.parse import urlsplit

import numpy as np

from ..news.fastsearch import FastIndex
from ..news.relevance_v2 import relevant_v2
from ..news.textnorm import key_terms
from . import rules as R
from .facts import HEADLINE_CHARS, HEADLINES_MAX, NEWS_FROM, assemble, check_known

INDEX = "E:/priced-in-pc/ccnews/index.sqlite"
WINDOW, TOP = 30 * R.DAY, 40
KEEP_TERMS = 1500                 # postings kept in memory


class RecentIndex(FastIndex):
    """The same search, over the documents first seen in the 30 days before as_of."""
    window = WINDOW

    def _eligible(self, pos: np.ndarray, t_as: int, doc_mod: Optional[tuple]) -> np.ndarray:
        return super()._eligible(pos, t_as, doc_mod) & (self.first_seen[pos] >= t_as - self.window)

    def postings(self, term: str) -> tuple:
        if len(self._post) > KEEP_TERMS:
            for old in list(self._post)[:KEEP_TERMS // 3]:
                del self._post[old]
        if len(self._stats) > 400:
            self._stats.clear()
        return super().postings(term)


def open_index(path=INDEX) -> RecentIndex:
    return RecentIndex(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True))


def headlines(index: RecentIndex, question: str, t: int) -> list[dict]:
    """At most five relevant headlines first seen before t, one per site, newest first."""
    terms = list(dict.fromkeys(key_terms(question)))
    hits, info = index.search(terms, datetime.fromtimestamp(t, timezone.utc), TOP)
    best, sites = [], set()
    for hit, in_title in zip(hits, info["title_terms"]):
        title, site = R.clean(hit.title)[:HEADLINE_CHARS].rstrip(), urlsplit(hit.url).netloc.lower().removeprefix("www.")
        if not title or site in sites or title.lower() in {x["title"].lower() for x in best}:
            continue
        if relevant_v2(terms, in_title, hit.matched_core, info["df"]):
            sites.add(site)
            seen = int(datetime.fromisoformat(hit.first_seen.replace("Z", "+00:00")).timestamp())
            best.append({"title": title, "site": site, "url": hit.url, "known_at": seen})
        if len(best) == HEADLINES_MAX:
            break
    return sorted(best, key=lambda x: (-x["known_at"], x["url"]))


def with_headlines(row: dict, found: list, count_tokens=None, trims=None, check: bool = True) -> dict:
    out = assemble(copy.deepcopy(row), found, count_tokens, trims)
    if check:
        check_known(out, R.ts(row["as_of"]))
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    from .build import commit, sha_file, token_counter, write_jsonl
    from .load import read_jsonl
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--index", default=INDEX)
    ap.add_argument("--time", type=int, help="time this many searches and stop")
    a = ap.parse_args(argv)
    data, t0 = Path(a.data), time.time()
    log = lambda s: print(f"[{time.time() - t0:5.0f} s] {s}", flush=True)
    rows = {s: read_jsonl(data / f"rows_{s}.jsonl") for s in R.SPLIT}
    cache_file, cache = data / "news_cache.jsonl", {}
    if cache_file.exists():
        for line in cache_file.read_text(encoding="utf-8").split("\n"):
            try:
                x = json.loads(line)
            except ValueError:               # a line cut off when the run was stopped
                continue
            cache[x["row_id"]] = x["found"]
    todo = [r for s in rows for r in rows[s] if r["row_id"] not in cache and date.fromisoformat(r["as_of"]) >= NEWS_FROM]
    todo.sort(key=lambda r: (r["as_of"], r["row_id"]))
    log(f"{len(todo)} searches to do, {len(cache)} already done")
    if todo:
        index = open_index(a.index)
        log("headline index open")
        if a.time:
            todo = sorted(todo, key=lambda r: R.h("timing", r["row_id"]))[:a.time]
        t1 = time.time()
        with open(cache_file, "a", encoding="utf-8", newline="\n") as f:
            for n, r in enumerate(todo, 1):
                found = headlines(index, r["question"], R.ts(r["as_of"]))
                f.write(json.dumps({"row_id": r["row_id"], "found": found}, ensure_ascii=False) + "\n")
                f.flush()
                cache[r["row_id"]] = found
                if n % 200 == 0 or n == len(todo):
                    log(f"{n}/{len(todo)}, {(time.time() - t1) / n:.2f} s a search")
        if a.time:
            return 0
    count, trims, files, out = token_counter(), Counter(), {}, data / "with_headlines"
    stats = {}
    for s, mine in rows.items():
        done = [with_headlines(r, cache.get(r["row_id"], []), count, trims) for r in mine]
        files[f"rows_{s}.jsonl"] = write_jsonl(out / f"rows_{s}.jsonl", done)
        stats[s] = {"rows": len(done), "rows since 6 Jan 2026": sum(date.fromisoformat(r["as_of"]) >= NEWS_FROM for r in done),
                    "rows with a headline": sum(bool(r["facts"]["news"]) for r in done)}
    base = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    for name, want in base["files_sha256"].items():
        if name.rsplit("/", 1)[-1].startswith("rows_"):
            continue
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(data / name, out / name)
        files[name] = sha_file(out / name)
        if files[name] != want:
            raise SystemExit(f"{data / name} is not the file the manifest describes")
    manifest = {"version": R.VERSION, "headlines": True, "code_commit": commit(), "built_from": base["files_sha256"], "files_sha256": files,
                "news_cache.jsonl": sha_file(cache_file), "headlines_found": stats, "trimmed": dict(trims)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8", newline="\n")
    log(json.dumps({"headlines_found": stats, "trimmed": dict(trims)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
