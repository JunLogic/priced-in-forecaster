# Base rates from resolved markets (method v1, design signal 3)

How often did markets like this one resolve YES? `python -m implied.method base-rate` answers from a small committed
table, so it needs no database, no network and about 0.15 s. The answer is a **weak prior** (step 2 of the record),
not a forecast. Status: implemented and tested; not yet used in any scored forecast, and no claim is made that it
improves one.

```
python -m implied.method base-rate "Will the SAVE Act become law before March 2027?" --category politics
    --horizon-days 78 [--open-price 0.2] [--series KXSAVEACT] [--exclude-event KXSAVEACT-27MAR] [--as-of 2026-12-12T00:00:00Z]
```

JSON on stdout: `matched` (class), `p0`, `n`, `n_yes`, `n_events`, `frequency`, `ci95`, the same three event-weighted,
`fallback_chain` (every class tried, with its numbers), `excluded_events`, `source`, `computation`, `warnings`, and
`base_rate`: the finished block for the forecast record. Exit 2 with `{"error": {"code", "message"}}` = refused.

Code: `src/implied/method/signals/base_rate.py` (service), `build_base_rates.py` (builder). Data:
`eval/method_v1/base_rates/` = `table.json` (what the service reads), `cells.csv` (category x horizon x price, for
people), `manifest.json` (source SHA-256s, counts dropped per filter, leak check, all numbers below).

## Definitions

- **Case**: one binary market that resolved YES or NO. Void and scalar settlements are dropped.
- **Reference time t_ref**: the first stored price at least 24 h after the market opened, and before it closed and
  settled. Kalshi: daily candle closes under the D-49 price rule (mid if both sides are quoted with a spread <= 10c,
  else a last trade <= 7 days old). Polymarket: its daily price history. Median lag after opening 1.5 days, p90 3.6, p99 33.
- **Opening price** = the price at t_ref. Polymarket markets have none (see "Opening price" below).
- **Horizon** = UTC date of the **stated deadline** minus UTC date of t_ref. Kalshi: the deadline the wording states
  (`data/kalshi_deadlines.py`, D-52, as in the question bank). Polymarket: the scheduled end date. Buckets: 0-7, 8-30,
  31-90, 91-180, 181-365, > 365 days. It is *not* the time to the actual settlement: see the next section.
- **Usable at T**: the settlement day and the deadline day both lie before T's UTC day. So `--as-of` is exact to the
  day, a pastcast never sees a later outcome, and the default is now.
- **Category**: Kalshi's series category (`world` -> geopolitics, `business` -> companies, `health` and
  `transportation` -> other); Polymarket from its tags. **Question type**: 17 keyword classes over the wording.

### Why the stated deadline and not the actual time to resolution

A "will X happen by <date>" market settles early exactly when X happens. Two biases follow, and both are avoided:
1. *Horizon.* Time to settlement is unknown when you forecast, and short values select YES. On the same markets the
   event-weighted frequency falls from 0.43 (settled within 7 days) to 0.14 (91-180 days) by actual time, but only from
   0.36 to 0.27 by stated deadline.
2. *Open cohorts.* A market that settled in June with a deadline next year is the YES half of a cohort whose NO half is
   still open. Those markets wait for their deadline: 2,233 markets in 493 events are left out of the table for it.
   Their event-weighted frequency is 0.60 [0.56, 0.65] (politics 0.74), against 0.34 for the markets kept.

### One event = one vote

`frequency` counts markets. `frequency_event_weighted` gives each event one vote: the YES share of its own markets in
the class, averaged over events. Both are always reported, because they answer different questions: "a random market of
this class" and "a random situation of this class". A 40-rung ladder is one situation, so the market-level Wilson
interval is too narrow (it treats rungs as independent). The event-weighted interval is Wilson with n = events; it is
conservative, since shares in [0, 1] vary less than 0/1 outcomes. When the two p0 differ by more than 0.05, or one event
holds over 20% of the class, the CLI says so. For a stand-alone yes/no question prefer the event-weighted value.
p0 is smoothed, (k + 1) / (n + 2), so it is never 0 or 1.

### Reference class and fallback

First class with **n >= 20 markets and >= 10 events**, from narrow to wide:
- without `--open-price`: series x horizon, series (if `--series`), category x question type x horizon, category x
  horizon, category, all;
- with it: series x price, category x horizon x price (the cell), category x price, all x price, and only then the
  list above. The price goes last because a market that opened at 0.97 has little in common with its category's mean.

### The target's own event

The table keeps counts per source event, the event id hashed (SHA-256, 12 hex digits). `--exclude-event` (event ticker,
market ticker or Polymarket slug) subtracts that event exactly from every class before the minimum n is checked; if
nothing is left, the query is refused. `--series` with an event ticker that is in the table is refused, and a series
with a single event in the table is taken to be the target's own and subtracted. Without `--exclude-event` the answer
carries a warning: **runners should always pass it.**

## What is in it

Built 2026-12-12 from kalshi.db (`552FBEE6...5106`) and pm.db (`1ADD9857...8BF5`), read-only.
**21,456 markets in 3,157 events** (Kalshi 19,883 / 2,974; Polymarket 1,573 / 183), settled 2025-07 to 2026-11-30.

| dropped, in this order | Kalshi markets | Polymarket markets |
|---|---|---|
| considered (Kalshi: markets with downloaded prices) | 106,308 | 10,798 |
| sports (`bank/sports.py`) | 406 | 7,511 |
| test-only events, D-54 | 32,360 | 686 |
| Kalshi TUNE split (203 events, ids from the committed `tasks_tune.json`) | 1,230 | - |
| not settled before 2026-12-01 (D-49) | 11,941 | 857 |
| void or scalar | 103 | 8 |
| no price >= 24 h after opening and before the close (mostly daily markets) | 30,423 | 13 |
| no stated deadline | 1,083 | 41 |
| deadline before t_ref (mostly "temperature today") | 6,741 | 14 |
| deadline on or after 2026-12-01 (open cohort) | 2,138 | 95 |
| **kept** | **19,883** | **1,573** |

D-54 and TUNE markets are dropped from their ids alone, before any settlement is read. The finished table is checked
against both lists (0 of 3,851 and 0 of 203 events found), and a test repeats the check on the committed file.

| category | markets | events | frequency [95% CI] | event-weighted [95% CI] |
|---|---|---|---|---|
| **all** | 21,456 | 3,157 | 0.373 [0.367, 0.379] | 0.342 [0.326, 0.359] |
| all without crypto (D-61) | 21,069 | 3,127 | 0.376 [0.370, 0.383] | 0.344 [0.328, 0.361] |
| politics | 3,721 | 878 | 0.296 [0.282, 0.311] | 0.312 [0.282, 0.343] |
| financials | 5,778 | 645 | 0.430 [0.417, 0.442] | 0.380 [0.344, 0.418] |
| elections | 3,152 | 581 | 0.262 [0.247, 0.277] | 0.337 [0.300, 0.377] |
| economics | 2,968 | 374 | 0.463 [0.445, 0.481] | 0.413 [0.365, 0.464] |
| science and technology | 1,675 | 283 | 0.278 [0.257, 0.300] | 0.350 [0.297, 0.407] |
| commodities | 2,729 | 138 | 0.509 [0.490, 0.528] | 0.427 [0.348, 0.511] |
| geopolitics | 444 | 103 | 0.142 [0.113, 0.177] | 0.141 [0.086, 0.221] |
| climate and weather | 527 | 91 | 0.391 [0.350, 0.433] | 0.288 [0.205, 0.388] |
| crypto | 387 | 30 | 0.202 [0.165, 0.244] | 0.145 [0.060, 0.310] |
| companies | 44 | 27 | 0.182 [0.095, 0.320] | 0.222 [0.106, 0.408] |

Culture (3 events) and other (4) are too small to use and fall back to "all". By stated horizon, event-weighted:
0.36 (0-7 d), 0.35, 0.32, 0.27 (91-180 d), 0.31, 0.28 (> 365 d, 38 events): flat within the intervals except 91-180 d.

By question type, event-weighted [95% CI] (events): nomination 0.28 [0.20, 0.37] (107); election result 0.35 [0.31,
0.40] (457); appointment 0.21 [0.13, 0.33] (65); departure 0.24 [0.17, 0.33] (112); legislation 0.36 [0.29, 0.43]
(175); court 0.30 [0.20, 0.43] (55); conflict 0.23 [0.13, 0.36] (50); rate decision 0.28 [0.19, 0.40] (68); data
release 0.47 [0.39, 0.55] (139); approval rating 0.23 [0.14, 0.35] (56); mention 0.20 [0.10, 0.36] (35); launch 0.30
[0.24, 0.38] (142). Types are keyword matches, not checked by hand: expect some wrong ones.

## Opening price (descriptive sanity check, not a result)

Kalshi only. If the table were mislabelled, this would show it.

| opening price | mean price | markets | events | frequency [95% CI] | event-weighted [95% CI] | mid quotes only (n) | last trade only (n) |
|---|---|---|---|---|---|---|---|
| 0.00-0.05 | 0.024 | 3,390 | 1,072 | 0.030 [0.025, 0.036] | 0.037 [0.027, 0.050] | 0.029 (1,961) | 0.031 (1,429) |
| 0.05-0.10 | 0.068 | 2,368 | 1,222 | 0.071 [0.061, 0.082] | 0.066 [0.053, 0.081] | 0.067 (1,832) | 0.084 (536) |
| 0.10-0.20 | 0.141 | 2,669 | 1,464 | 0.129 [0.117, 0.142] | 0.135 [0.119, 0.154] | 0.136 (2,006) | 0.109 (663) |
| 0.20-0.30 | 0.243 | 1,622 | 1,111 | 0.215 [0.196, 0.236] | 0.217 [0.193, 0.242] | 0.213 (1,312) | 0.223 (310) |
| 0.30-0.40 | 0.346 | 1,256 | 926 | 0.357 [0.331, 0.384] | 0.332 [0.302, 0.363] | 0.369 (1,023) | 0.305 (233) |
| 0.40-0.50 | 0.445 | 1,151 | 821 | 0.460 [0.432, 0.489] | 0.421 [0.387, 0.455] | 0.476 (899) | 0.405 (252) |
| 0.50-0.60 | 0.544 | 1,105 | 792 | 0.581 [0.552, 0.610] | 0.543 [0.508, 0.577] | 0.574 (842) | 0.605 (263) |
| 0.60-0.70 | 0.645 | 1,005 | 717 | 0.624 [0.594, 0.653] | 0.603 [0.567, 0.638] | 0.614 (792) | 0.662 (213) |
| 0.70-0.80 | 0.748 | 1,181 | 803 | 0.720 [0.693, 0.745] | 0.740 [0.709, 0.769] | 0.730 (900) | 0.687 (281) |
| 0.80-0.90 | 0.847 | 1,313 | 827 | 0.825 [0.803, 0.844] | 0.833 [0.806, 0.857] | 0.840 (1,006) | 0.775 (307) |
| 0.90-0.95 | 0.924 | 1,007 | 634 | 0.917 [0.898, 0.932] | 0.910 [0.885, 0.930] | 0.926 (842) | 0.867 (165) |
| 0.95-1.00 | 0.976 | 1,816 | 637 | 0.928 [0.915, 0.939] | 0.893 [0.867, 0.915] | 0.970 (1,042) | 0.871 (774) |

- Opening prices carry information and are roughly calibrated. The intervals ignore that rungs and series repeat, and
  this is one pooled period, so differences of a few points mean nothing here. It is not evidence of a trading edge.
- **Above 0.95 the D-49 price is unreliable when it comes from a last trade**: 13% of those markets resolved NO against
  3% for mid quotes. Typical case: one stray trade at 0.98 while the ask is 0.75. Worth knowing wherever D-49 prices are used.
- **Polymarket has no opening price here.** Its history has no bid or ask, and an untraded market shows a default near
  0.5: markets "opening" at 0.40-0.60 resolved YES about 22% of the time. They count only in classes without a price.

## Selection bias: read before using a number

1. **Listing.** A market exists because someone found the question open and interesting. "Markets about a ceasefire
   resolved YES x%" is not "ceasefires happen x% of the time".
2. **Ladders and lists.** Much of the frequency is question design: rungs are placed around the expected value (hence ~0.4
   to 0.5 in economics, commodities and financials) and an N-candidate list resolves YES about once in N.
3. **Price history.** Kalshi prices were downloaded for non-recurring events and one event per recurring series and
   month (D-49), and only for markets with volume. 3.13 M markets in the database have no stored price
   and are not in the table.
   Events count as they closed after 2025-07-01; markets that settled earlier are missing.
4. **Polymarket** events were chosen by volume at download and mostly settled from June 2026 on; its categories (geopolitics,
   crypto, culture) rest on few events, and before mid-2026 an `--as-of` query sees hardly any of them.
5. **Exclusions are not random.** D-54 and TUNE remove many of the liquid events of Sep-Nov 2026.
6. **Horizon at opening.** The table measures markets ~1.5 days old. A question still open after six months has survived
   six months in which it could have resolved, so its rate can differ. Not measured here.
7. **Dependence.** Weekly events of one series, and twins on both venues, are counted as separate events.

## Do not use it for

- **`hidden_price` and `stale_anchor` with `--open-price`**: that is the price you are asked to estimate.
- Counting the price twice: a price-conditioned p0 already contains the market's view.
- A training label, a calibration fit, or a claim about markets' accuracy. It is a lookup table.
- Any question where a real reference class exists (CPI prints, Fed meetings, incumbents): build that one.

## Rebuild

```
python -m implied.method.signals.build_base_rates --kalshi-db E:/priced-in-pc/kalshi.db --pm-db E:/priced-in-pc/pm.db
```
About 30 s, deterministic (same databases and code give the same `table.json`). Bump `SCHEMA` in `base_rate.py` on any
change of buckets, question types, categories or layout; the service refuses a table of another schema.

Proposed, not done: name this command in the skill's step 2 (needs a METHOD_VERSION bump), have the runners pass
`--exclude-event`, and measure a horizon "still open N days before the deadline" instead of at opening.

### Pilot targets and their twins (D-85.3)

`query` loads the refusal set of the pilot from the committed candidate files `eval/method_v1/pilot/pilot_pull_*.json`
(all pulls: tickers, event tickers, `twin_events`, `event:` cluster links, `base_rate_refuse_events`; no prices needed;
code in `signals/pilot_refusal.py`). A `--series` that names one of them is refused (`pilot_target`, exit 2); every pilot
event that is a row of the table is removed from every class, like the own event. `--exclude-event` of a pilot event is
fine (nothing more to remove). The answer reports `pilot_refusal` (files, names, events removed).
