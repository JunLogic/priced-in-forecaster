"""Does the market-close rule run ahead of what FRED had published? Checked against archived vintages.

    python -I scripts/feeds/check_publication_lag.py        # network; writes eval/feeds/publication_lag.csv

For every daily series downloaded from FRED that ALFRED archives, and every as-of day ``t`` from 1 Sep to 30 Nov 2026: the observations the
market-close rule would let a task read at ``t`` (00:00 UTC) are compared with the ALFRED vintage of day ``t - 1``,
which holds everything published by the end of that New York day (a few hours after ``t``, so the comparison favours
the rule). A series *lags* if the vintage lacks any such observation. The rule side is read from the FRED raw files,
so the result does not depend on how the series is dated in the current mapping.

``fred:SP500`` and ``fred:DJIA`` are not on ALFRED (HTTP 404). For them the same comparison is made against the
Internet Archive's captures of FRED listed in ``CAPTURES``: the rule at 00:00 UTC of the capture day against what
FRED showed when captured, later that day (which again favours the rule).

Keyless public endpoints; every vintage and capture asked for is before the sealed window, and a capture other than
the one asked for is refused; only dates and counts are written or printed.
"""

from __future__ import annotations

import csv
import gzip
import io
import re
import sys
import time
import urllib.parse
import urllib.request
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "feeds"))

from build_feeds import DEFAULT_RAW, load_files, read_manifest  # noqa: E402
from implied.data.models import to_ts  # noqa: E402
from implied.feeds import sources  # noqa: E402
from implied.feeds.store import SEAL, iso_utc  # noqa: E402

SERIES = {"NASDAQ100": "America/New_York", "NIKKEI225": "Asia/Tokyo", "DFEDTARU": "America/New_York", "DCOILWTICO": "America/New_York",
          "DCOILBRENTEU": "America/New_York", "DHHNGSP": "America/New_York"}
CAPTURES = {  # series: (what was captured, capture times UTC)
    "SP500": ("https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500",
              "20260918010930 20261005210233 20261014212547 20261102060716 20261111060200 20261113060123 "
              "20261117030645 20261119060651 20261124060129 20261125060133 20261126060138 20261128060208"),
    "DJIA": ("https://fred.stlouisfed.org/series/DJIA",
             "20260917231130 20260919001432 20261004140100 20261008204359 20261103165828 20261105164251 "
             "20261107100124 20261109091836 20261118033329 20261123092600")}
FIRST_AS_OF, LAST_AS_OF = date(2026, 9, 1), date(2026, 11, 30)
OBS_START = "2026-08-01"
OUT = ROOT / "eval/feeds/publication_lag.csv"


def vintage_values(code: str, vintages: list[str]) -> dict[str, set[str]]:
    """{vintage: observation dates that have a value in it}."""
    out = {}
    for n in range(0, len(vintages), sources.VINTAGE_BATCH):
        batch = vintages[n:n + sources.VINTAGE_BATCH]
        query = urllib.parse.urlencode({"id": ",".join([code] * len(batch)), "cosd": ",".join([OBS_START] * len(batch)),
                                        "coed": ",".join([sources.LAST_DATE] * len(batch)),
                                        "vintage_date": ",".join(batch)}, safe=",")
        data = sources.http_get(f"https://alfred.stlouisfed.org/graph/alfredgraph.csv?{query}")
        rows = [r for r in csv.reader(io.StringIO(data.decode("utf-8-sig"))) if r]
        if set(rows[0][1:]) != {f"{code}_{v.replace('-', '')}" for v in batch}:
            raise ValueError(f"{code}: unexpected columns")
        for j, column in enumerate(rows[0][1:], 1):
            stamp = column.rsplit("_", 1)[1]
            vintage = f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:]}"
            have = {r[0] for r in rows[1:] if r[j] not in ("", ".")}
            if have and max(have) > vintage:  # a vintage cannot hold its own future: the endpoint ignored the date
                raise ValueError(f"{code} {vintage}: not a real vintage (holds {max(have)})")
            out[vintage] = have
    return out


def captured_dates(url: str, stamp: str) -> list[str]:
    """Observation dates with a value in one archived capture (CSV download or series page)."""
    assert stamp[:8] < SEAL[:10].replace("-", "")
    request = urllib.request.Request(f"https://web.archive.org/web/{stamp}id_/{url}",
                                     headers={"User-Agent": sources.USER_AGENT})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                served = re.search(r"/web/(\d{14})", response.geturl())
                if not served or served[1] != stamp:  # the archive may redirect to a neighbouring capture
                    raise ValueError(f"asked for capture {stamp}, served another")
                data = response.read()
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(10)
    time.sleep(3)
    text = (gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data).decode("utf-8-sig", errors="replace")
    if "fredgraph.csv" in url:
        return [r[0] for r in csv.reader(io.StringIO(text))
                if len(r) > 1 and re.fullmatch(r"\d{4}-\d\d-\d\d", r[0]) and r[1] not in ("", ".")]
    found = re.findall(r"(\d{4}-\d\d-\d\d):(?:(?!\d{4}-\d\d-\d\d).){0,200}?series-meta-observation-value", text, re.S)
    if len(set(found)) != 1:
        raise ValueError(f"capture {stamp}: latest observation not found on the page")
    return found[:1]


def compare(series_id: str, evidence: str, as_of: str, vintage: str, points: list, published_last: str,
            published: set[str] | None) -> dict:
    t = iso_utc(to_ts(as_of))
    allowed = [p.obs_date for p in points if OBS_START <= p.obs_date < as_of and p.available_at_utc <= t]
    missing = [d for d in allowed if (d > published_last if published is None else d not in published)]
    return {"series_id": series_id, "evidence": evidence, "as_of": as_of, "vintage": vintage,
            "rule_last_obs": max(allowed), "vintage_last_obs": published_last,
            "obs_not_yet_published": len(missing), "oldest_not_yet_published": min(missing) if missing else ""}


def report(code: str, rows: list[dict]) -> None:
    mine = [r for r in rows if r["series_id"] == f"fred:{code}"]
    age = [(date.fromisoformat(r["as_of"]) - date.fromisoformat(r["vintage_last_obs"])).days for r in mine]
    print(f"{code:13s} {mine[0]['evidence']:7s} comparisons {len(mine):3d}  rule ahead on "
          f"{sum(r['obs_not_yet_published'] > 0 for r in mine):3d}  most obs ahead "
          f"{max(r['obs_not_yet_published'] for r in mine)}  age of newest published value: "
          f"{min(age)}..{max(age)} days", flush=True)


def main() -> None:
    raw = Path(DEFAULT_RAW)
    manifest = read_manifest(raw)
    as_ofs = [(FIRST_AS_OF + timedelta(days=i)).isoformat() for i in range((LAST_AS_OF - FIRST_AS_OF).days + 1)]
    vintages = [(date.fromisoformat(a) - timedelta(days=1)).isoformat() for a in as_ofs]
    assert max(vintages) < SEAL[:10]
    rows = []
    for code, tz in SERIES.items():
        # a fresh feeds_raw holds no FRED file for a series that is now read through ALFRED: fetch it, cut to the seal
        files = load_files(raw, manifest, "fred", code) or sources.fetch_adapter("fred", code, tz)
        points = sources.rows_from_raw("fred", code, tz, files)
        published = vintage_values(code, vintages)
        rows += [compare(f"fred:{code}", "alfred", a, v, points, max(published[v]), published[v])
                 for a, v in zip(as_ofs, vintages)]
        report(code, rows)
    for code, (url, stamps) in CAPTURES.items():
        points = sources.rows_from_raw("fred", code, "America/New_York", load_files(raw, manifest, "fred", code))
        for stamp in stamps.split():
            day = f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}"
            last = max(captured_dates(url, stamp))
            assert last <= day, (code, stamp, last)
            rows.append(compare(f"fred:{code}", "wayback", day, stamp, points, last, None))
        report(code, rows)
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
