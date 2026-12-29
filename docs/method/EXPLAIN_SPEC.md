# The explaining report: contract between the reasoning (track A3) and the page (track A2)

Written 23 Dec 2026 by the lead of Prompt 90. The page renders ONE plain JSON structure, the **view** (`explain-v1`), built by
`src/implied/method/harness/explain.py`. The page never reads the record directly. Old records (harness-v0.3 and before) and
new ones (v0.4, with a breakdown and a story) give the same view, so both sides can be built and tested apart.

## The view
```
{"version": "explain-v1",
 "question": {"text", "yes_if", "deadline", "edge_cases": [...]},
 "as_of", "made_at", "model",
 "structure": {"kind": "single" | "chain" | "routes", "note": str|null},
 "parts": [                                   # 1 part for "single", 2 to 4 for "chain" and "routes"
   {"id": "A", "name": "Labor wins", "question": "...", "given": null | "Labor wins",
    "start": {"p", "lo", "hi", "weak": bool, "kind": "category" | "same_kind" | "history" | "market" | "judgement",
              "sentence", "source_label", "source_url", "n", "k", "n_events", "rule", "cases", "pages", "counts"},
    "steps": [{"id", "name", "learned", "why", "log_lr", "on": bool, "kind": "news" | "market",
               "source_label", "source_url", "published_at", "note": str|null}],
    "p": expit(logit(start.p) + sum of log_lr of the steps that are on)}],
 "q": single: p_A | chain: p_A * p_B * ... | routes: p_A + p_B + ... (the parts exclude each other; at most 1),
 "range": {"lo", "hi", "start_only": [lo, hi], "strength_only": [lo, hi], "votes": [q, ...] (only when the judge was asked more than once)},
 "answer": {"pct": 10, "odds": "about 1 in 10", "words": "Unlikely, but quite possible", "because": str|null},
 "would_change": [{"event", "when", "direction": "up" | "down", "why"}],     # 2 to 4; [] for old records
 "unknowns": [{"title", "text", "from": "code" | "model"}],
 "not_used": [{"name", "text", "why", "source_url"}],
 "market_says": null | {"p", "title", "url", "note"},                        # shown last; the forecast never saw it
 "expert": {...}}                                                             # everything on the v0.3 page
```
`given` is the condition of a chain's link: P(B | A). The first link has none.

## Arithmetic
* Inside a part: log-odds add (`arithmetic.forecast_arithmetic`). Parts combine by product (chain) or sum (routes).
* **Without this step**: q recomputed with that one step off, everything else unchanged. It does not depend on the order.
* **Running total**: q after each step in the page's order, with the later steps not applied yet.
* **Range** ("how much this depends on our choices"): q over the grid start in {lo, p, hi} (all parts move together) x
  strength factor in {0.5, 1, 1.5} on every log_lr that is on. lo and hi are the smallest and largest of the 9 values. It is
  not a confidence interval and the page says so. A market start's lo/hi are its bid and ask. A weak start is widened by
  0.7 in log-odds each way beyond its own interval, or by `start.widen` (1.4) when its past questions ran for a very different time.
  With several runs of the judge the range also covers every run's answer, and the page opens this text with them: "We asked three times, with the same starting point: 9%, 21%, 24%. We show the
  middle one." More than 15 points apart, it adds that the forecast is not stable and should be read as a range (`report.UNSTABLE`).
* **Whose step explains the gap** (reader against us). Let x be the vector of all inputs in log-odds (each part's start, each
  step's strength, an off step = 0), and G(x) = logit(q(x)). The share of input i is the Aumann-Shapley value on the straight
  path from ours (x0) to the reader's (x1): (x1_i - x0_i) * integral over t in [0,1] of dG/dx_i(x0 + t (x1 - x0)) dt.
  The shares add up to G(x1) - G(x0) exactly. For a single-part question dG/dx_i = 1, so a share is just the difference of that
  step. Use fixed Gauss-Legendre nodes and test the sum to 1e-6. Python and JavaScript must give the same numbers.

## New judgement fields (v0.4)
* every USED item and web item: `name` (at most 7 words), `learned` (one sentence: what we found out), `why` (one sentence:
  why that moves the forecast), and `part` (a part id; only when the question has a breakdown). `reason` stays for old records.
* top level: `because` (one sentence, no probability in it), `would_change` (2 to 4), `unknowns` (0 to 4 short strings).
* **Number rule**: no sentence written by the model may state a probability that differs from the calculation. A percentage, "1 in
  N", "N out of M" or 0.xx in a sentence is allowed only when it is in the item's own source text or claim, or when it equals a
  number that code computed for that place (rounded). Otherwise the judgement is refused with the sentence quoted.

## Which way a price may push (harness-v0.4.1)
A `market_context` item has `suggests`: the chance of its part that this price alone points to, or null. With s0 the part's start and x its log_lr: x has the sign of
logit(suggests) - logit(s0) and is at most 0.1 larger; several prices on one side share the largest gap; |x| <= 0.4 when `suggests` is null; a `needed` price at or above s0
cannot push down. A market that asks the part but is too thin to start from suggests its own price. When the part starts from a
market price, another price moves it by at most gap x w / (w + w0), with w and w0 the liquidity weights of the two (`price_weight`): the money behind them decides the split.

## The record
A breakdown lives in `record.decomposition` (`product` or `sum_exclusive`) with an additive schema change: a sub-question may
carry its own `start`, and an evidence item may name its `part`. L1 recomputes every part and q. Old records stay valid.

### The v0.4 fields, exactly (track A3, `schema.PartsRecord`)
A new record says `log.method_version = "method-v0.6"` and `updates.prior_source = "parts"`. It ALWAYS has a decomposition; "single" is one part.
* `decomposition.formula`: `product` (1 part = single, 2 to 4 = chain) or `sum_exclusive` (routes); `decomposition.note` = structure.note.
* `decomposition.sub_questions[]`: `id` ("A".."D"), `name`, `text` (= question), `given`, `p`, `reason`, and
  `start` = {`kind`, `p`, `lo`, `hi`, `weak`, `sentence`, `source_label`, `source_url`, `published_at`, `n`, `k`, `n_events`, `event_votes`,
  `ticker`, `shared_by`, `note` (why it is weak, in plain words), `widen`, and for a count `rule`, `cases` [{`case`, `yes`, `how`}], `pages` (the other pages opened for it that name some of the cases) and `counts` (the separate counts behind a pooled start: {`sentence`, `k`, `n`, `p`, `rule`, `source_label`, `source_url`})}. A `category` rate describes whole questions, so the parts of a breakdown share it:
  each starts at rate^(1/n) in a chain and rate/n in routes (`shared_by` = n). A market that asks a conditional part without the condition is a weak `market` start. `lo`/`hi` are the start's own interval, BEFORE the 0.7 widening of a weak start:
  explain.py widens it. `kind` "judgement" is not produced.
* `evidence[]`: as before plus `part`, `kind` ("news" | "market"), `name`, `learned`, `why`, `note` (what code did to it: half strength,
  already in the price, same fact twice), `log_lr_model` (the model's own number when code lowered it), `source_label`. `enabled: false` with a `note`
  or a `why` belongs in `not_used`.
* `story`: {`because`, `would_change`: [{`event`, `when`, `direction`, `why`}], `unknowns`: [str]} (the model's; code adds its own unknowns).
* market_says: `pack["_target"]` (also `result["target"]`) = {`ticker`, `price`, `bid`, `ask`, `title`, `url`, `caveat` (another last date, very little money), ...}, null if no market asks the question.
* `updates.sum_log_lr` is the whole move in log-odds (logit q minus logit of the combined starts), so the old arithmetic identities still hold.

## Words for strengths
none |x| < 0.05; slightly < 0.25; somewhat < 0.6; strongly from there. The reader's choices set 0, 0.15, 0.4 and 0.9 with sign.
