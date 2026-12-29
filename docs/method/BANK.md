# Method v0 question bank (phase M2)

Code: `src/implied/method/bank/` and `src/implied/method/chain.py`. Spec: `DESIGN_method_v0.md` (signals 1 and 1b, and
the L2 forecast layer). Version constant: `implied.method.bank.BANK_VERSION` (now `bank-v0.3`; bump it on any change
to sampling, strata, question text or the task schema). v0.3 holds the fixes from the M2 review
(`docs/reviews/REVIEW_method_m1_m5.md` on the review branch): twins, clusters, the deadline rule, guarded replays, label
checks, `evaluation_only`.

## What it does

`method sample` pulls every open Kalshi event (public API, no key, read-only), keeps the D-48 core categories without
sports, drops the D-54 test-only events, puts each market in a stratum, finds families, and draws a seeded bank of
questions for three modes. Every sampled market's price at as_of goes into an append-only hash chain. Each question
becomes a **Task** (what the agent sees) and a **Target** (what it is scored against), written to different folders.

```
python -m implied.method sample [--seed N] [--n-hidden 40] [--n-stale 24] [--n-forecast 40] [--per-event 2]
                                [--out runs/method/bank] [--chain runs/method/chain/snapshots.jsonl]
                                [--no-stale] [--no-raw] [--from-raw DIR]
python -m implied.method tasks show <bank> [--mode M] [--i N | --task-id ID]   # the agent payload, as a runner shows it
python -m implied.method tasks check <bank> [--chain FILE]                    # guards, file hashes, labels vs chain; exit 1 on a problem
python -m implied.method chain head <chain.jsonl>                             # SEQ and HASH to note in git or a message
python -m implied.method chain verify <chain.jsonl> [--expect-head SEQ:HASH]  # also finds a cut or rebuilt chain
```

Output of one run, `runs/method/bank/<bank_id>/` (bank_id = as_of as `YYYYMMDDTHHMMSSZ`; never overwritten):

| path | contents | who reads it |
|---|---|---|
| `tasks/<mode>.jsonl` | one agent payload (`Task.agent_view()`) per line | runners |
| `targets/targets.jsonl` | one `Target` per line: snapshot, target specs, baselines, chain entry | scorers only, never runners |
| `manifest.json` | seed, command, funnel, distribution of the pull, thresholds, draw report, file SHA-256s, chain head, D-54 result | people |
| `raw/` | every response body, gzipped, with `manifest.json` = SHA-256 of each body as received | `--from-raw` replays |

The same raw folder and seed rebuild byte-identical task files offline (checked on the smoke bank). A replay always uses
the pull's own as_of (`raw/pull.json`, or the bank's manifest for older banks); another `--as-of` is refused, because
those prices are not prices of that time. A bank whose snapshots are already in the chain cannot be appended again:
replay with `--chain none`.

## Strata (named constants in `bank/strata.py`)

| stratum | rule | why |
|---|---|---|
| liquid | volume >= `LIQUID_MIN_VOLUME` = 50,000 contracts AND open interest >= `LIQUID_MIN_OI` = 5,000 AND both sides quoted with spread <= `LIQUID_MAX_SPREAD` = 3c | a 3c spread pins the mid to +-1.5c, well below the KL differences we score; open interest means money is at stake now. Labels for hidden_price and stale_anchor come from here. |
| thin | volume >= `THIN_MIN_VOLUME` = 1,000 AND (volume < `THIN_MAX_VOLUME` = 20,000 OR open interest < `THIN_MAX_OI` = 2,000 OR spread > `THIN_MIN_SPREAD` = 5c OR one side empty) | traded (below 1,000 contracts the "price" is a market maker's quote, not a crowd's) but thin on at least one measure. The design's target: forecast mode samples here. |
| middle | neither | not sampled (a gap keeps the strata apart) |
| untraded | volume < 1,000 | not sampled |

Every sampled market also needs a D-49 price (mid if the spread is <= 10c, else a last trade <= 7 days old) in
`PRICE_BAND` = [0.03, 0.97].

**Observed distribution** (live pull of 12 Dec 2026 05:44 AEDT, `20261211T184358Z`: 18,840 open events, 165,021
markets, of which 42,513 binary markets in 10,231 events are in the D-48 core scope with a D-49 price):

| quantile | p10 | p25 | p50 | p75 | p90 | p95 | p99 | share = 0 |
|---|---|---|---|---|---|---|---|---|
| volume (contracts) | 0 | 0 | 0 | 226 | 4,322 | 15,840 | 173,526 | 62.0% |
| open interest | 0 | 0 | 0 | 176 | 1,975 | 6,304 | 75,344 | 62.5% |
| 24 h volume | 0 | 0 | 0 | 0 | 23 | 297 | 5,135 | 86.1% |
| spread (85% of markets quote both sides) | 1c | 4c | 5c | 9c | 10c | 19c | 98c | |

So liquid ~ the top 2% by volume and thin ~ p80 to p95. Stratum counts in that pull: liquid 865 markets / 302 events,
thin 5,862 / 2,080, middle 789 / 413, untraded 34,997 / 9,125. After the filters (sports, D-54, band): liquid 252 / 126,
thin 3,369 / 1,485.

## Filters (`sample.filter_rows`, `sample.draw`)

- **Scope:** the live log's (`implied.live.collect.kalshi_rows`): Kalshi series category in the D-48 core and not
  sports by tag; binary, open.
- **Sports:** `bank/sports.py`: category `sports`/`esports`, the repo's sports tag list (`splits.is_sports`), league
  series tickers (`KXNFL...`), then a keyword fallback on the wording (Super Bowl, NBA, golf, ...). Errs on the side of
  excluding. The smoke pull lost 43 markets to it (23 by ticker, 17 "golf", 3 others).
- **D-54:** `forecaster/exclusions.py` (`Exclusions.has_market`) drops every listed event (3,830 markets in the smoke
  pull); every output then passes `check_rows` and `check_events` before anything is written, and `tasks check`
  re-runs them.
- **Deadlines:** a question whose stated deadline (`kalshi_deadlines.stated_deadline`, else the close date) or close
  time is too near is skipped: >= `HIDDEN_MIN_DAYS` = 2 days for hidden_price and stale_anchor, >= `FORECAST_MIN_DAYS`
  = 10 days (horizon 7 + margin 3) for forecast. A passed deadline means the answer is public and the market only awaits
  settlement.
- **Market-derived series** are not used in the denied modes: categories `financials`, `commodities` and series
  `KXFED*`, `KXINX*`, `KXNASDAQ*`, ... (`MARKET_DERIVED_*`), because futures, options or CME FedWatch quote the same
  probability; estimating them measures copying another market, not evidence -> probability. Forecast mode keeps them.
- **Wording that links to kalshi.com or polymarket.com** (any field, the early-close text included) drops the market and
  is counted (none in the smoke pull).

## The draw

Events in a seeded hash order (`--seed`, default the as_of date as YYYYMMDD). **Each event serves one mode, with at
most `--per-event` (2) questions**, so a family is never split across modes and no event dominates.
**A cluster (next section) is treated exactly like an event:** one mode, at most 2 questions. The order:
1. hidden_price: liquid; 2. stale_anchor: liquid, open since before as_of - 8 days, with an anchor (k drawn per market
from {3, 5, 7} by a seeded hash; the next k is tried if that one has none); 3. forecast: thin. Shortfalls are reported.

## Twins and clusters (`bank/twins.py`)

Kalshi lists one question under several events (`KXTRUMPADMINLEAVE-26JUN-SCHE` at 0.295 and `KXCHEUNGOUT-26DEC-27JAN01` at
0.285), and different events often hang on one fact. Both rules are deterministic word-and-date rules over the pull.

- **Twin** of a market: a market of another event with similar wording (IDF cosine >= 0.60; 0.75 if one side is
  narrower), the same named outcome, the same condition words (vice, nominee, primary, run, removed, nominal, ...),
  deadlines within 45 days and a comparable strike (within 25%, or 2 units of a count). At most 4 per event and 12 per
  question, nearest first. In the denied modes twins join `denied_tickers`, their prices go to `Target.twin_snapshot`
  (never to the Task), and the leak guard protects those prices like family prices.
- **`denied_tickers` is NOT a sufficient block.** The twin rule misses pairs, and a price can also be worked out from
  other markets. In hidden_price and stale_anchor the runner's market tool must refuse the price of EVERY open market,
  and nothing may read `<bank>/raw/`, `<bank>/targets/`, the chain file or any bank's `tasks/forecast.jsonl`.
- **Cluster**: `Target.cluster_links` names what a question hangs on: its event, its twins' events, events with nearly the
  same title and deadline, a named person or company (`who:`), the US presidential race of a year (`race:`), and an
  unusual number shared by 2 or 3 events of one category and month (`number:1550@2026-12/...`). Two sampled questions are
  linked if one's event is among the other's links or they share any other link; `Target.cluster_id` is the connected
  set within the bank. **Scorers cap and bootstrap on `cluster_id`, not on the event.** For several banks together,
  recompute it: `twins.assign_clusters(targets)`. The manifest reports events and clusters.

## Families (`bank/families.py`)

All open binary markets of one event, if there are at least two: `family_id` = `kalshi-family:<event>`, `relation`,
ordered `members`, `labels` (yes sub-titles) and `strikes`.
- `mutually_exclusive`: the event's flag (buckets ordered by strike, candidates by label);
- `ladder_above`: all `greater`/`greater_or_equal` with a numeric floor, ordered ascending (P(YES) non-increasing);
- `ladder_below`: all `less`/`less_or_equal` with a numeric cap, ordered ascending (P(YES) non-decreasing); also date
  ladders whose labels read "Before <date>"/"By <date>" (strikes are ISO dates, "strictly before");
- `other`: anything else.

## Task and Target (`bank/tasks.py`)

Task fields (= the agent payload; a Task has no field that can hold a target):
`task_id` (`<mode>:kalshi:<ticker>:<bank_id>`), `bank_id`, `bank_version`, `mode`, `as_of` (ISO UTC), `as_of_ts`,
`venue`, `market_id`, `ticker`, `event_ticker`, `question` {`text`, `resolution_criteria` (rules_primary),
`edge_cases` (rules_secondary sentences, early-close condition, close/expiry times), `deadline`, `deadline_source`,
`close_time`, `expiration_time`, `settlement_sources` (names; kalshi.com links dropped), `event_title`}, `family`
{`family_id`, `relation`, `members`, `labels`, `position`, `strikes`} (no prices), `visible_price` {price, bid, ask, source, at}
(forecast only), `anchor` {price, k_days, at, source} (stale_anchor only), `denied_tickers` (hidden_price and
stale_anchor: the target, its whole family and its known twins; not sufficient, see above; forecast: empty),
`horizon_days` (forecast: 7), `instructions`, `evaluation_only` (always true).

`question.deadline` is the EARLIER of the deadline the wording states and the close date; `deadline_source` says which
(`close_time (before the stated 2028-12-31, wording:title)`). `KX2028RRUN` ("run for the 2028 nomination", decided before
1 Jan 2028) was a year late without it. `question_block(task)` is the exact `ForecastRecord.question`; runners show it
and the agent copies it.

Target fields: `task_id`, `bank_id`, `mode`, `market_id`, `ticker`, `event_ticker`, `series_ticker`, `family_id`,
`family_relation`, `stratum`, `category`, `as_of`, `as_of_ts`, `snapshot` {key, price, price_source, bid, ask,
last_price, spread, volume, volume_24h, open_interest, updated_time, chain_path, chain_seq, chain_hash},
`family_snapshot` (each member's price at as_of, for the leak scanner), `twin_snapshot` (the same for the twins),
`cluster_id`, `cluster_links`, `evaluation_only`, `targets` [{kind, value, due_utc}], `baselines`,
`anchor`, `notes`.

| mode | agent sees | targets | baselines |
|---|---|---|---|
| forecast | the price at as_of | `price_t_plus_7` (due as_of + 7 d), `outcome` (due at expiry); filled later by the resolver | `no_change` = price at as_of |
| hidden_price | no price; must not look up `denied_tickers` or market/odds/aggregator sites | `price_at_as_of` = the snapshot price | `uniform` 0.5, `stratum_base_rate` (scorer) |
| stale_anchor | the price k days earlier, with its time | `price_at_as_of` = the snapshot price | `anchor` |

**Leak guard** (`check_agent_view`, run on every task when it is built and again by `tasks check`): raises
`TaskLeakError` (a `forecaster.world.LeakError`; never catch it and continue) if the payload links to a market site,
carries a price field its mode does not allow, or writes a protected price (the target's price, bid, ask, last trade
and, in the denied modes, every family member's and twin's price) outside the market's static wording, in any form: `0.63`,
`.63`, `0.630`, `63c`, `63¢`, `63%`, `63 cents`, `63 percent`, `63 pct`, and deci-cent forms (`63.5%`, `0.635`).
A protected value that occurs in the listing-time wording (a strike "63%" when the price is 0.63) is not a leak; it
is recorded in `Target.notes` (8 of 104 smoke tasks, all from family prices coinciding with strike text).

**`tasks check`** also re-hashes the files against `manifest.json`, compares every label and snapshot with its chain entry
(and verifies the chain), and refuses repeated lines, a twin missing from `denied_tickers` and a cluster in two modes.
Scorers call `check_bank` before they read a label. If the chain file is not found, `labels_check` says "skipped".

**Never training data.** Tasks, Targets and the manifest carry `evaluation_only: true`.
`implied.method.trainable.assert_trainable(rows)` refuses such rows, any row with as_of on or after 2026-12-01 (D-49) and
any row without an as_of; builders of training sets must call it (not yet wired into the trainprep builders).
State on 13 Dec (review MF-S1): NO builder calls it. The trainprep builders do not read method data, and the only fit in
the method stack, `h1 fit`, has its own date split and stays "implemented, not adopted": every method record is dated after
1 December, so `assert_trainable` would refuse all of them until D-49 gets an exception (open item 7 below). Whoever writes
the first builder of training rows from method data must call it next to `exclusions.check_rows`.

## Hash chain (`src/implied/method/chain.py`)

One JSONL file, one entry per line: `seq`, `kind` (`snapshot`, `record`, `resolution`, `change`, `look`), `key`,
`written_utc`, `payload`, `prev_hash`, `row_hash`, with `row_hash = implied.live.db.row_hash(prev_hash, entry,
ENTRY_FIELDS)` (the live log's formula; the first entry links to 64 zeros). API: `Chain(path).append(kind, payload,
key=None)`, `.append_many([(kind, payload[, key]), ...])` (one locked write), `.verify()` -> {ok, rows, seq, head,
kinds} or {ok: False, broken_at, why}, `.head()` -> (seq, hash) (checks the last entry's own hash),
`.entries(kind=None)`; module functions `append`, `append_many`, `verify`, `head`, `entries`. Appends take a lock file
(`<file>.lock`, O_EXCL; safe with several writers on Windows) and refuse to write on top of a damaged tail. The chain
alone cannot show that its last lines were cut or that all of it was rebuilt: note `chain head` in git after each append
and pass it to `verify --expect-head`. The bank appends one `snapshot` entry per sampled
market (price, book, volume, open interest, the raw page and its SHA-256, the stratum, the anchor) and pins
(seq, hash) in the Target. Runners, the resolver and daily updates use the other kinds.

## Smoke run (12 Dec 2026, network read-only, no model calls)

```
cd E:\priced-in-pc\priced-in-m2
$env:CUDA_VISIBLE_DEVICES='-1'; $env:PYTHONPATH='E:\priced-in-pc\priced-in-m2\src'
E:\priced-in-pc\priced-in\.venv\Scripts\python.exe -m implied.method.bank.sample --seed 20261212 --out runs/method/bank --chain runs/method/chain/snapshots.jsonl
```

Bank `runs/method/bank/20261211T184358Z/` (bank-v0.2; pull 109 s, 95 pages, then 24 candle requests):
hidden_price 40 tasks from 29 events (all liquid), stale_anchor 24 from 18 events (k = 3: 9, 5: 10, 7: 5; no anchor
missing), forecast 40 from 30 events (all thin). Family relations of the 104 tasks: mutually_exclusive 40,
ladder_above 23, ladder_below 19, other 11, none 11. D-54 guard passed; `tasks check` OK; chain verified (snapshots
seq 105-208, head `4F686163...5582`). An earlier bank of the same morning, `20261211T183930Z` (bank-v0.1, chain seq
1-104), is superseded: reading it showed forecast questions past their deadline and hidden-price questions priced by
futures/FedWatch, fixed in v0.2 (see `SUPERSEDED.txt` in that folder).

The same raw pull rebuilt with bank-v0.3 (offline, no chain, seed 20261212; smoke-tested): 93 tasks from 68 events in 66
clusters; 16 of the 53 denied-mode tasks have twins (43 twin prices). Run on the v0.2 bank, the twin rule finds all five
pairs the review named, its 104 tasks (77 events) are only 63 clusters (17 of the tasks are about the 2028 presidential
race), and the deadline rule changes 12 of its deadlines, the 12 the review counted. The replay is 11 stale_anchor tasks
short only because the raw folder has candles for the old draw's markets alone; with an anchor for every market the draw
fills 40/24/40 in 73 clusters. One pull now offers at most 123 hidden-price questions in 89 clusters.

## Open decisions (for the architecture chat)

1. Thresholds above (liquid 50k/5k/3c, thin 1k-20k/2k/5c) were set from one pull; revisit after a week of pulls.
2. Scope = the D-48 core categories (as in the live log). Entertainment, mentions and crypto are out; say if the
   method should cover them.
3. `MARKET_DERIVED_*` excludes financials/commodities and Fed/index series from the denied modes. The denylist for the
   runner (M3) should still add CME FedWatch and options-chain sites if those modes ever include such series.
4. Election-result markets that are past election day but before their wording's deadline (a 2026 House race whose
   deadline reads "in 2026") stay in forecast mode; their answer is largely public. A rule "event date passed" needs
   the event date, which the wording does not always state.
5. Each event and cluster serves one mode. One pull offers about 89 liquid clusters for hidden_price and stale_anchor
   together; the pilot (~200 questions, >= 150 independent units) needs several days of pulls, and the same clusters come
   back every day. Say whether "at least 150 events" should read "at least 150 clusters".
6. All questions on one US presidential race are one cluster (at most 2 per bank). That is the strict reading: a state
   primary and the general election are related, but not the same question. Say if the race link should go.
7. The design fits H1 on our own scored forecasts, all dated after 1 December: that needs an explicit exception to D-49
   (`assert_trainable` refuses them).
8. The raw folder is ~18 MB gzipped per pull (400 MB plain); keep it (label audits) or pass `--no-raw`.
