"""Source adapters: download, cut to the seal, parse, and date by publication.

Downloading and building are separate. :func:`fetch_adapter` writes raw files that have already been cut to the
sealed window; :func:`rows_from_raw` reads only those files, so ``feeds.db`` can be rebuilt without the network.

No adapter prints or keeps a response before it has been cut. Free public endpoints only, no keys, no logins.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import time as _time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass, replace
from datetime import date, datetime, time, timedelta, timezone
from typing import Callable, Iterable, Optional
from zoneinfo import ZoneInfo

from .store import SEAL, epoch, iso_utc

__all__ = ["USER_AGENT", "RawFile", "Point", "end_of_day", "http_get", "fetch_adapter", "rows_from_raw"]

USER_AGENT = "feeds-research/0.1"  # a generic client name: no personal details go to any service
RELEASE_TZ = "America/New_York"
DAILY_START = "2024-01-01"
VINTAGE_OBS_START = "2023-01-01"
FIRST_VINTAGE = "2025-01-01"
LAST_DATE = "2026-11-30"
BINANCE_FIRST_MONTH = (2025, 1)
VINTAGE_BATCH = 12

Getter = Callable[[str], bytes]


@dataclass(frozen=True)
class RawFile:
    name: str
    adapter: str
    code: str
    url: str
    data: bytes  # already cut to the seal
    rows_cut: int = 0
    original_sha256: str = ""


@dataclass(frozen=True)
class Point:
    obs_date: str
    value: float
    available_at_utc: str
    vintage: Optional[str] = None
    raw_name: str = ""


def end_of_day(day: str, tz: str) -> str:
    """The first instant after ``day`` in ``tz``, as UTC text."""
    return iso_utc(datetime.combine(date.fromisoformat(day) + timedelta(days=1), time(0), ZoneInfo(tz)))


def _open(day: str, tz: str) -> bool:
    return end_of_day(day, tz) < SEAL


def http_get(url: str, tries: int = 3, pause: float = 1.0) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                data = response.read()
            _time.sleep(pause)
            return data
        except urllib.error.HTTPError as error:
            if error.code in (400, 401, 403, 404) or attempt == tries - 1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == tries - 1:
                raise
        _time.sleep(5.0 * (attempt + 1))
    raise AssertionError("unreachable")


def _raw(name: str, adapter: str, code: str, url: str, original: bytes, data: bytes, cut: int) -> RawFile:
    return RawFile(re.sub(r"[^\w.\-]+", "_", name), adapter, code, url, data, cut, hashlib.sha256(original).hexdigest())


def _csv_text(header: list[str], rows: list[list[str]]) -> bytes:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return out.getvalue().encode("utf-8")


def _read_csv(data: bytes) -> tuple[list[str], list[list[str]]]:
    rows = [r for r in csv.reader(io.StringIO(data.decode("utf-8-sig"))) if r]
    if not rows:
        raise ValueError("empty CSV")
    return rows[0], rows[1:]


def _cut_csv(data: bytes, date_column: str, tz: str, read: Callable[[str], str] = str) -> tuple[bytes, int]:
    header, rows = _read_csv(data)
    i = header.index(date_column)
    keep = [r for r in rows if _open(read(r[i]), tz)]
    return _csv_text(header, keep), len(rows) - len(keep)


def _number(text) -> Optional[float]:
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if value == value else None


def _points(pairs: Iterable[tuple[str, object]], tz: str, raw_name: str) -> list[Point]:
    out = []
    for day, text in pairs:
        value = _number(text)
        if value is not None and _open(day, tz):
            out.append(Point(day, value, end_of_day(day, tz), None, raw_name))
    return out


# -- FRED market series ---------------------------------------------------------------------------------------

def _fetch_fred(code: str, tz: str, get: Getter) -> list[RawFile]:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}&cosd={DAILY_START}&coed={LAST_DATE}"
    original = get(url)
    data, cut = _cut_csv(original, "observation_date", tz)
    return [_raw(f"fred__{code}.csv", "fred", code, url, original, data, cut)]


def _parse_fred(code: str, tz: str, files: list[RawFile]) -> list[Point]:
    out = []
    for f in files:
        header, rows = _read_csv(f.data)
        i, j = header.index("observation_date"), header.index(code)
        out += _points(((r[i], r[j]) for r in rows), tz, f.name)
    return out


def delay(points: list[Point], days: int) -> list[Point]:
    """For a series published late and without vintages: nothing is available before ``days`` calendar days after
    00:00 UTC of its observation date. Rows that this moves into the sealed window are dropped."""
    out = []
    for p in points:
        floor = iso_utc(datetime.combine(date.fromisoformat(p.obs_date) + timedelta(days=days), time(0), timezone.utc))
        available = max(p.available_at_utc, floor)
        if available < SEAL:
            out.append(replace(p, available_at_utc=available))
    return out


# -- US Treasury par yields -----------------------------------------------------------------------------------

def _us_date(text: str) -> str:
    return datetime.strptime(text, "%m/%d/%Y").date().isoformat()


def _fetch_treasury(code: str, tz: str, get: Getter) -> list[RawFile]:
    """One file per year, and per month in 2026 so that no response reaches December. Holds every tenor."""
    base = "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv"
    query = "type=daily_treasury_yield_curve&page&_format=csv"
    urls = [(str(y), f"{base}/{y}/all?field_tdr_date_value={y}&{query}") for y in (2024, 2025)]
    urls += [(f"2026{m:02d}", f"{base}/all/2026{m:02d}?field_tdr_date_value_month=2026{m:02d}&{query}")
             for m in range(1, 12)]
    out = []
    for label, url in urls:
        original = get(url)
        data, cut = _cut_csv(original, "Date", tz, _us_date)
        out.append(_raw(f"treasury__{label}.csv", "treasury", "par_yields", url, original, data, cut))
    return out


def _parse_treasury(code: str, tz: str, files: list[RawFile]) -> list[Point]:
    out = []
    for f in files:
        header, rows = _read_csv(f.data)
        i, j = header.index("Date"), header.index(code)
        out += _points(((_us_date(r[i]), r[j]) for r in rows), tz, f.name)
    return out


# -- New York Fed reference rates (published the next business day) -------------------------------------------

def _next_day_available(day: str, following: Optional[str], tz: str) -> str:
    return end_of_day(following or (date.fromisoformat(day) + timedelta(days=5)).isoformat(), tz)


def _fetch_nyfed(code: str, tz: str, get: Getter) -> list[RawFile]:
    url = (f"https://markets.newyorkfed.org/api/rates/{code}/search.json?"
           f"startDate={DAILY_START}&endDate={LAST_DATE}&type=rate")
    original = get(url)
    entries = sorted(json.loads(original)["refRates"], key=lambda e: e["effectiveDate"])
    keep = []
    for n, e in enumerate(entries):
        following = entries[n + 1]["effectiveDate"] if n + 1 < len(entries) else None
        if _next_day_available(e["effectiveDate"], following, tz) < SEAL:
            keep.append({"effectiveDate": e["effectiveDate"], "percentRate": e.get("percentRate"),
                         "nextEffectiveDate": following})
    data = json.dumps({"refRates": keep}, indent=0).encode("utf-8")
    return [_raw(f"nyfed__{code.split('/')[-1]}.json", "nyfed", code, url, original, data, len(entries) - len(keep))]


def _parse_nyfed(code: str, tz: str, files: list[RawFile]) -> list[Point]:
    out = []
    for f in files:
        for e in json.loads(f.data)["refRates"]:
            available = _next_day_available(e["effectiveDate"], e["nextEffectiveDate"], tz)
            value = _number(e["percentRate"])
            if value is not None and available < SEAL:
                out.append(Point(e["effectiveDate"], value, available, None, f.name))
    return out


# -- ECB reference rates --------------------------------------------------------------------------------------

def _fetch_ecb(code: str, tz: str, get: Getter) -> list[RawFile]:
    quote, base = code.split("/")
    url = (f"https://data-api.ecb.europa.eu/service/data/EXR/D.{base}+{quote}.EUR.SP00.A?"
           f"startPeriod={DAILY_START}&endPeriod={LAST_DATE}&format=csvdata")
    original = get(url)
    data, cut = _cut_csv(original, "TIME_PERIOD", tz)
    return [_raw(f"ecb__{base}_{quote}.csv", "ecb", code, url, original, data, cut)]


def _parse_ecb(code: str, tz: str, files: list[RawFile]) -> list[Point]:
    """``QUOTE/BASE``: units of QUOTE per BASE, crossed from the two euro rates of the same day."""
    quote, base = code.split("/")
    out = []
    for f in files:
        header, rows = _read_csv(f.data)
        c, d, v = (header.index(k) for k in ("CURRENCY", "TIME_PERIOD", "OBS_VALUE"))
        per_euro: dict[str, dict[str, float]] = {}
        for r in rows:
            if (value := _number(r[v])) is not None:
                per_euro.setdefault(r[d], {})[r[c]] = value
        out += _points(((day, x[quote] / x[base]) for day, x in sorted(per_euro.items()) if quote in x and base in x),
                       tz, f.name)
    return out


# -- BIS central bank policy rates ----------------------------------------------------------------------------

def _fetch_bis(code: str, tz: str, get: Getter) -> list[RawFile]:
    url = (f"https://stats.bis.org/api/v2/data/dataflow/BIS/WS_CBPOL/1.0/D.{code}?"
           f"startPeriod={DAILY_START}&endPeriod={LAST_DATE}&format=csv")
    original = get(url)
    data, cut = _cut_csv(original, "TIME_PERIOD", tz)
    return [_raw(f"bis__CBPOL_{code}.csv", "bis", code, url, original, data, cut)]


def _parse_bis(code: str, tz: str, files: list[RawFile]) -> list[Point]:
    out = []
    for f in files:
        header, rows = _read_csv(f.data)
        d, v = header.index("TIME_PERIOD"), header.index("OBS_VALUE")
        out += _points(((r[d], r[v]) for r in rows), tz, f.name)
    return out


# -- Binance public data --------------------------------------------------------------------------------------

def _candle_day(open_time: str) -> str:
    stamp = int(open_time)
    while stamp > 10**11:  # milliseconds, or microseconds in files from 2025
        stamp //= 1000
    return datetime.fromtimestamp(stamp, timezone.utc).date().isoformat()


def _binance_file(code: str, tz: str, label: str, url: str, get: Getter) -> RawFile:
    original = get(url)
    with zipfile.ZipFile(io.BytesIO(original)) as archive:
        names = archive.namelist()
        if len(names) != 1:
            raise ValueError(f"{url}: expected one file, found {len(names)}")
        text = archive.read(names[0]).decode("utf-8")
    rows = [r for r in csv.reader(io.StringIO(text)) if r and r[0].isdigit()]
    keep = [r for r in rows if _open(_candle_day(r[0]), tz)]
    header = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "trades",
              "taker_base", "taker_quote", "ignore"]
    return _raw(f"binance__{code}__{label}.csv", "binance", code, url, original, _csv_text(header, keep),
                len(rows) - len(keep))


def _fetch_binance(code: str, tz: str, get: Getter) -> list[RawFile]:
    base = "https://data.binance.vision/data/spot"
    out, (year, month) = [], BINANCE_FIRST_MONTH
    last = date.fromisoformat(LAST_DATE)
    while (year, month) <= (last.year, last.month):
        label = f"{year}-{month:02d}"
        try:
            out.append(_binance_file(code, tz, label, f"{base}/monthly/klines/{code}/1d/{code}-1d-{label}.zip", get))
        except urllib.error.HTTPError as error:
            if error.code != 404 or (year, month) != (last.year, last.month):
                raise
            for d in range(1, last.day + 1):  # the last monthly file is not out yet
                day = f"{label}-{d:02d}"
                if _open(day, tz):
                    out.append(_binance_file(code, tz, day, f"{base}/daily/klines/{code}/1d/{code}-1d-{day}.zip", get))
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return out


def _parse_binance(code: str, tz: str, files: list[RawFile]) -> list[Point]:
    out = []
    for f in files:
        header, rows = _read_csv(f.data)
        c = header.index("close")
        out += _points(((_candle_day(r[0]), r[c]) for r in rows), tz, f.name)
    return out


# -- Yahoo Finance chart endpoint -----------------------------------------------------------------------------

def reduce_yahoo(original: bytes, tz: str) -> tuple[bytes, int]:
    """Keep the daily bars before the seal and nothing else: the response's metadata carries a live quote."""
    result = json.loads(original)["chart"]["result"][0]
    zone = ZoneInfo(result["meta"]["exchangeTimezoneName"])
    stamps = result.get("timestamp", [])
    quote = result["indicators"]["quote"][0]
    keep = [i for i, s in enumerate(stamps) if _open(datetime.fromtimestamp(s, zone).date().isoformat(), tz)]
    out = {"symbol": result["meta"]["symbol"], "currency": result["meta"].get("currency"),
           "exchangeTimezoneName": result["meta"]["exchangeTimezoneName"], "timestamp": [stamps[i] for i in keep]}
    for name in ("open", "high", "low", "close", "volume"):
        out[name] = [quote[name][i] for i in keep]
    return json.dumps(out, separators=(",", ":")).encode("utf-8"), len(stamps) - len(keep)


def _fetch_yahoo(code: str, tz: str, get: Getter) -> list[RawFile]:
    first = int(datetime.fromisoformat(DAILY_START).replace(tzinfo=timezone.utc).timestamp())
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(code)}?"
           f"period1={first}&period2={epoch(SEAL)}&interval=1d")
    original = get(url)
    data, cut = reduce_yahoo(original, tz)
    return [_raw(f"yahoo__{code}.json", "yahoo", code, url, original, data, cut)]


def _parse_yahoo(code: str, tz: str, files: list[RawFile]) -> list[Point]:
    out = []
    for f in files:
        d = json.loads(f.data)
        if d["symbol"] != code:
            raise ValueError(f"{f.name}: symbol {d['symbol']} is not {code}")
        zone = ZoneInfo(d["exchangeTimezoneName"])
        days = [datetime.fromtimestamp(s, zone).date().isoformat() for s in d["timestamp"]]
        if len(set(days)) != len(days):
            raise ValueError(f"{f.name}: two bars on one date")
        out += _points(zip(days, d["close"]), tz, f.name)
    return out


# -- ALFRED real-time vintages --------------------------------------------------------------------------------

def parse_vintage_list(page: str) -> list[str]:
    block = re.search(r'id="form_selected_vintage_dates".*?</select>', page, re.S)
    if not block:
        raise ValueError("no vintage list on the ALFRED page")
    return sorted(set(re.findall(r'<option value="(\d{4}-\d{2}-\d{2})"', block[0])))


def select_vintages(vintages: list[str]) -> list[str]:
    """Every vintage in the span published before the seal, plus the one in force when the span starts."""
    usable = [v for v in sorted(vintages) if _open(v, RELEASE_TZ)]
    before = [v for v in usable if v < FIRST_VINTAGE]
    return before[-1:] + [v for v in usable if v >= FIRST_VINTAGE]


def _fetch_alfred(code: str, tz: str, get: Getter) -> list[RawFile]:
    page_url = f"https://alfred.stlouisfed.org/series/downloaddata?seid={code}"
    page = get(page_url)
    every = parse_vintage_list(page.decode("utf-8", errors="replace"))
    chosen = select_vintages(every)
    if not chosen:
        raise ValueError(f"{code}: no vintage before the seal")
    listing = json.dumps({"series": code, "vintages": chosen}).encode("utf-8")
    out = [_raw(f"alfred__{code}__vintages.json", "alfred", code, page_url, page, listing,
                len(every) - len([v for v in every if _open(v, RELEASE_TZ)]))]
    end = min(LAST_DATE, chosen[-1])
    for n in range(0, len(chosen), VINTAGE_BATCH):
        batch = chosen[n:n + VINTAGE_BATCH]
        query = urllib.parse.urlencode({"id": ",".join([code] * len(batch)),
                                        "cosd": ",".join([VINTAGE_OBS_START] * len(batch)),
                                        "coed": ",".join([end] * len(batch)),
                                        "vintage_date": ",".join(batch)}, safe=",")
        url = f"https://alfred.stlouisfed.org/graph/alfredgraph.csv?{query}"
        original = get(url)
        header, rows = _read_csv(original)
        expected = {f"{code}_{v.replace('-', '')}" for v in batch}
        if set(header[1:]) != expected:
            raise ValueError(f"{code}: unexpected columns {header[1:4]}...")
        out.append(_raw(f"alfred__{code}__{n // VINTAGE_BATCH:02d}.csv", "alfred", code, url, original, original, 0))
    return out


def _snapshots(code: str, files: list[RawFile]) -> list[tuple[str, dict[str, float], dict[str, str]]]:
    """(vintage, {observation: value}, {observation: raw file}) in vintage order."""
    found: dict[str, tuple[dict[str, float], str]] = {}
    for f in files:
        if f.name.endswith(".json"):
            continue
        header, rows = _read_csv(f.data)
        for j, column in enumerate(header[1:], 1):
            stamp = column.rsplit("_", 1)[1]
            vintage = f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:]}"
            values = {r[0]: v for r in rows if (v := _number(r[j])) is not None}
            found[vintage] = (values, f.name)
    return [(v, found[v][0], {d: found[v][1] for d in found[v][0]}) for v in sorted(found)]


def _months_back(day: str, months: int) -> str:
    d = date.fromisoformat(day)
    total = d.year * 12 + d.month - 1 - months
    return date(total // 12, total % 12 + 1, d.day).isoformat()


def derive(values: dict[str, float], kind: Optional[str]) -> dict[str, float]:
    """A transform of one vintage's snapshot. Monthly and quarterly observations are dated to the first day."""
    if kind is None:
        return dict(values)
    lag, ratio = {"yoy12": (12, True), "yoy4": (12, True), "mom": (1, True), "diff": (1, False)}[kind]
    out = {}
    for day, value in values.items():
        previous = values.get(_months_back(day, lag))
        if previous is None or (ratio and previous <= 0):
            continue
        out[day] = 100.0 * (value / previous - 1.0) if ratio else value - previous
    return out


def vintage_points(snapshots: list[tuple[str, dict[str, float], dict[str, str]]], kind: Optional[str] = None,
                   tz: str = RELEASE_TZ) -> list[Point]:
    """One row per (observation, vintage) wherever the value is new or changed."""
    last: dict[str, float] = {}
    out = []
    for vintage, values, names in snapshots:
        if not _open(vintage, tz):
            continue
        for day, value in sorted(derive(values, kind).items()):
            if day in last and abs(last[day] - value) <= 1e-12 * max(1.0, abs(value)):
                continue
            last[day] = value
            out.append(Point(day, value, end_of_day(vintage, tz), vintage, names[day]))
    return out


def _parse_alfred(code: str, tz: str, files: list[RawFile], kind: Optional[str] = None) -> list[Point]:
    return vintage_points(_snapshots(code, files), kind, tz)


# -- dispatch -------------------------------------------------------------------------------------------------

_FETCH = {"fred": _fetch_fred, "treasury": _fetch_treasury, "nyfed": _fetch_nyfed, "ecb": _fetch_ecb,
          "bis": _fetch_bis, "binance": _fetch_binance, "yahoo": _fetch_yahoo, "alfred": _fetch_alfred}
_PARSE = {"fred": _parse_fred, "treasury": _parse_treasury, "nyfed": _parse_nyfed, "ecb": _parse_ecb,
          "bis": _parse_bis, "binance": _parse_binance, "yahoo": _parse_yahoo}


def raw_code(adapter: str, code: str) -> str:
    """Series that come out of one download share it (the Treasury file holds every tenor)."""
    return "par_yields" if adapter == "treasury" else code


def fetch_adapter(adapter: str, code: str, tz: str, get: Getter = http_get) -> list[RawFile]:
    return _FETCH[adapter](code, tz, get)


def rows_from_raw(adapter: str, code: str, tz: str, files: list[RawFile], transform: Optional[str] = None,
                  lag_days: Optional[int] = None) -> list[Point]:
    if adapter == "alfred":
        if tz != RELEASE_TZ:  # vintage dates are US dates: another zone could stamp a row before it was published
            raise ValueError(f"{code}: ALFRED vintages are dated in {RELEASE_TZ}, not {tz}")
        points = _parse_alfred(code, tz, files, transform)
    elif transform:
        raise ValueError(f"no transform {transform} for {adapter}")
    else:
        points = _PARSE[adapter](code, tz, files)
    return delay(points, lag_days) if lag_days else points
