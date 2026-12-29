# The forecast harness

Two versions live side by side. **harness-v0.4** (next section) is what the `forecast` command and the /forecast skill run. **harness-v0.3** is what
benchmarks and track records were frozen with; `run_forecast` still defaults to it, and `--harness v0.3` runs it by hand. The rest of this file describes v0.3
unless it says otherwise.

## harness-v0.4: a forecast that explains itself
Now harness-v0.4.14 (the last two sections). v0.4.7 came with prompt judge-v10 ("Words and numbers have to agree" below says what is new). v0.4.6 was v0.4.5 plus the fixes of the third review (`docs/reviews/REVIEW_skill_explain_3.md`); the only
forecasts made with it are ten questions with the local model (Asia brief, 23 December), whose faults led to v0.4.7. Status: implemented and tested offline with stub models. The five real questions in
`DEMO\forecasts_v04` (three times each, the middle run is shown) were run with v0.4.4, and so is the A5 comparison. Of v0.4.5 there are two real reruns, of one judge step each (Li Qiang and Albanese, 23 December). None of the five has an outcome yet, and no accuracy result exists: whether v0.4 forecasts as well as v0.3 is not known. A5 (`A5_RESULT.md`, SMOKE, against hidden prices) found no clear difference by its fixed rule, with every average leaning towards v0.4 being a little further from the market.

| step | who | what | module |
|---|---|---|---|
| plan | model | 1 to 4 parts (chain, exclusive routes, or whole), each with names, before any market is shown | `plan` |
| search, hide | code | markets per part and name; a market whose wording is close to the question, or to its opposite, is hidden first | `find` |
| choose | model | markets and similar settled questions, from titles and rules only; which market (hidden ones too) asks the question or its exact opposite | `plan` |
| reveal | code | hash of the choice, then prices and counts; a starting point per part; news, original reports first | `reason`, `signals/same_kind` |
| count | model, checked by code | live mode, only for parts with a weak start: past cases of the same kind from a page. Made before the judge sees anything | `counts` |
| judge | model | strengths and plain sentences; in live mode it searches the web and opens pages | `reason` |
| scan | code | the web searches of every count and judge step, for betting odds or a published chance on the question | `odds_seen` |
| finish | code | half or no weight for weak, repeated or already priced items; sums; limits; L1; report | `reason`, `explain`, `report` |

- **One run is not a stable number.** The same question, run twice on 23 December, gave 9% and then 48% (Li Qiang), 9% and then 21% (Darwin Port). With Claude, `--votes 3` is therefore the
  default: the judge is asked three times independently, and the page shows the middle run whole (its numbers and its sentences) with all three answers next to it. A vote that is not valid
  does not count. Past cases are counted twice, separately (`counts.pool`): distinct cases are put together, a case on which the counts disagree is left out, two numbers from pages
  meet halfway in log-odds. If only one of the two finds cases that fit, the start lies halfway between it and the broad rate (`counts.one_sided`). Two counts of fewer than 10 cases each, or cases that a count itself calls dependent, stay a weak start (`counts.thin_pool`). The plan and the choice are still made once,
  so the three answers understate how much a whole new run can move. A local model and `--votes 1` give one run.
- **v0.4.8, after the study of why v0.4 does not forecast better** (`docs/method/A5_WHY.md` on branch `a5-why`). Built and unit-tested; ten forecasts of the Asia brief were made with it, and nobody knows whether it helps.
  - *Counts from memory* get half of the say. If the page lists the cases but not how they ended (`outcomes_from`), the start lies halfway between the count and the broad rate, is weak, and the
    page says that nobody checked the outcomes. 
  - *A price ladder without a number of its own* (all other steps on one side) shows the judge the prices of those steps. The hidden question stays hidden.
  - *After the review of v0.4.7* (`docs/reviews/REVIEW_harness_v047.md`: BLOCK, three kinds of untrue sentence, no leak, no wrong number): the reason that code writes follows the way the whole answer
    moved, not the sum of the steps; an item that does not fit together is described as that; a market that names somebody whom the question does not name, or whose title shares too little, is
    hidden without a comparison (all five wrong comparisons of the Asia brief are now stopped); the short list says why an item was dropped; a sentence about something else takes no side.
  - *A sister market is not the hidden one.* The hidden market's code name can be the beginning of another's. The safety check now compares whole names; before, it stopped one A5 forecast for nothing.
  - *The second review* (`REVIEW_harness_v048.md`): BLOCK twice more (ladders of dates crashed; then a check for the hidden market had become too loose), CLEAR at the fourth look, on dab9e77. If one of two counts was checked and the other
    remembered, only the checked one counts.
  - *`--starts three`* (off by default, with three votes): the judges begin at the count, at the rougher start from before the count, and halfway. If these are not three different places, all begin in one. The page shows the middle run whole. No extra call.
    It needs its own test on at least 30 new questions, with a rule fixed before, before it may become the default.
- **Words and numbers have to agree** (v0.4.7, `agree`). In the ten local runs the model had copied our answer templates: the push 0.3 and the chance 0.5 in 9 of 10, and in 5 of 10 the
  whole answer of the choose step, so that "the market that asks the question" was simply the first on the list. Some reasons went against their own number, and a headline sentence said "likely" beside 31%.
  - *Templates* describe each value (`<number from -1.5 to 1.5>`) and hold no number, id or `...`. Template text in an answer is refused. The older v0.3 template never held numbers.
  - *Direction.* The judge writes its reason, then `towards` (Yes, No, neither), then the number. `towards`, clear direction words ("moves the forecast down", "toward No") and the sign must agree. If not, the item
    goes back once; if it still contradicts itself it does not count and the page says so. Code reads only plain phrases: over 1,006 older items it raised no false alarm, and it saw direction words in very few of them, so `towards` does most of the work.
  - *The main reason* is checked against the finished number. A local model always writes it again in one small call that is told the side of 50% and the biggest steps; Claude only if its sentence contradicts the
    number. If that fails too, code writes a plain sentence. `result.json` (`meta.because`) says who wrote it. The number never changes in this step.
  - *Relevance.* Every chosen market needs `shared` (the one decision, person, vote or event that both turn on), `link` and `if_yes` (more likely, less likely, no different), stated before any price is seen. "No
    different", nothing shared or a bare country drops it. Whether a stated link is any good is still the model's word. A market that only the model calls "the same question" stays hidden, but is shown as the
    comparison only if its words cover a third of the question's.
- **What keeps the answer hidden, and what does not** (repaired after `docs/reviews/REVIEW_skill_explain.md`).
  - *Web searches.* Denied sites cannot be opened, but a search summary can quote them. `odds_seen` reads every tool result of the count and judge steps. A try that saw odds on the question
    is dropped and asked again once (`steps/judge2-again`). If that happens again, the run is kept, `answer_hidden` is not ok (it does not make the record invalid), the page warns
    at the top and under "What we don't know", and the scoreboard no longer compares it with the market. Odds count as being about something else only if the text names somebody else and nobody from
    the question; in doubt it is a hit. It cannot see odds without a number, it can miss unusual forms, and it cannot see what the model knows from its training. The prompt forbids looking for odds; that alone did not work.
  - *A session* does not log its searches, so the check says that nobody looked. The judgement may carry `"saw_odds": "what it said"`; the page then warns as above.
  - *Free text.* Similar wording only hides a market. It sets limits or becomes "What the market says" only if the choose step names it; limits also need the same last date. A user who knows the
    market can name it with `--compare-with TICKER` (hidden, shown at the end, no limits).
  - *The opposite question* ("someone other than X", "X loses") is hidden too, and its price is shown as 1 minus p, with a note.
  - *Other outcomes of the same event* stay visible on purpose. Together they can say much the same as the hidden price; the page says so.
  - *On disk.* In a session, `pack.json` names the hidden market but holds no price of it until the forecast is finished. The price snapshot itself is on this PC; only the instructions keep the model from it.
- **Reruns.** `--reuse <folder>` takes over every step whose prompt is word for word the same, and scans what it takes over. `--keep plan,choose` also takes over these two when only their prompt text has
  changed since (refused if the list of markets on offer differs). Set a run aside only for a named fault, and write the reason down. `scripts/method/rescan_report.py` corrects the check and the page of an older run without a model call.
- Records are `method-v0.6` (`schema.PartsRecord`); older records and `METHOD_VERSION` are unchanged.
- **Time.** Past questions that ran more than 3 times shorter or longer than this one has left are a rough guide: the sentence that the reader sees says so and the
  range is twice as wide as for other weak starts. A count of past cases from a page is tried first: the model lists the cases, code adds them up, opens the page
  and looks for them there. Whether each case ended as the model says is not checked by code; the report lists them.
- **Prices as pushes.** The market nearest to a part is its starting point (`closest` in the choose step). Any other price needs `suggests`, the chance it alone
  points to: code refuses a push away from it or past it, more than 0.4 without it, and a downward push from a "needed" price above the start. What a price suggests
  is still the model's own statement, so a wrong push is hard to make, not impossible.
- **When a price moved.** Kalshi's `updated_time` does not say it (99.5% of the markets whose quotes changed between 21 and 22 Dec kept theirs). "Already in the price"
  goes by trades in the last 24 hours, else by a change between our own daily snapshots (`Snapshot.alive_at`). A model sentence about when a price moved is refused.
  `market.liquidity_weight` still halves by `updated_time`, because v0.3 is frozen with it.
- **Two prices on one contest** share the say by the money behind them (`reason._share`). A strong item that code has to leave out (no date, a page of the same day as the prices) goes back to the
  model once, so that no sentence rests on something that does not count (`run4.lost_items`). A sentence never says "I", and an event under "what would change our mind" may not go both ways.
- A sentence may state a chance only if its source or the code does (`sentences`).
- With three votes: plan, choose, up to two counts, three judge runs, and at most one repair for each count and each judge run, plus one more for each of them that saw betting odds (`run4`), and one if the main reason contradicts the number. With `--votes 1`: three calls, one more for a count. A local model gets no count (it has no web) and always one call for the main reason.
- If the account's usage limit stops a run, start the same command with the same `--out` again: finished steps whose prompt is unchanged are reused.
- The settled questions are in `E:\priced-in-pc\skill_index\same_kind-v1.json.gz` (outside git: it holds outcomes; `IMPLIED_SAME_KIND`). Rebuild with
  `python -m implied.method.signals.same_kind`. Without it, parts start from the category.
- Benchmark arms `V4+M`, `V4+M-GKG`, `V4L30+M` are S+M, S+M-GKG and L30+M with v0.4. Tests: `tests/method/test_harness_v4.py`, `test_harness_v45.py`, `test_harness_v47.py`.

### The drawing of "How we got here"

Implemented and unit-tested. Drawn for 17 saved valid forecasts; every form was looked at, and the gallery at 1280 and 390 px, light, dark and in print layout. Read once by a fresh model reader, not yet by a person, and no model has proposed a drawing yet.

- `report.render_page(view)` draws with `drawing.figure`: code looks at the shape of the finished view and picks a form. The river (`graphics.py`, Arjun's choice of 24 December) is the answer to every
  doubt. `report.DEFAULT_GRAPHIC = "river"` switches the other forms off everywhere, and `demo-page --graphic river` does it for one page.

  | Form | Picked when (first rule that is met) | Data |
  |---|---|---|
  | `clue` | one piece of news moved it by at least 20 points and did at least 60% of all movement | the steps |
  | `ladder` | the forecast used the prices of other bars or other dates, at least two neighbours have a believable price, and none of them contradicts our own forecast by 5 points or more | `view["neighbours"]["ladder"]`, from the pack |
  | `record` | 20 or more past cases, at most three steps, and the news moved the forecast by less than 5 points and by less than half of the smaller side (4% to 9% is not "hardly") | the list of cases |
  | `window` | the question has a last day, and at least two of the things that could still come have a time of their own | `would_change`, `when_span` |
  | `river` | everything else (9 of the 17) | |
  | `delta` | never picked, and not offered to a model: it shows who else could win, not how we got here. In the gallery only. Needs two rivals at 8% or more, one of them used as evidence | `view["neighbours"]["rivals"]` |

- **`apart`** (our path next to the market's price) stands only in the last section, "What the market says", because it shows the hidden price. No other form gets that price: `neighbours` leaves out the
  question's own ticker. Under "How we got here" a test looks for it.
- **The checks** run on every drawing except the river itself. `drawing.check`: each printed number must be one of the view's, or stand inside a sentence of the view; no script, link, picture or outside
  resource. `drawing.check_places`: the figures, water levels and widths are compared one by one with the value that belongs in that place, worked out again from the view. Numbers inside sentences get
  only the first check; calendar labels, text places and the widths of the "still to come" bars get none. A drawing that fails, or raises, becomes the river, with a note on stderr.
- **A model's idea** (`drawing_idea.py`) is off. `forecast --drawing-idea` makes one more model call after the forecast is fixed and saves the answer as `drawing.json`; `demo-page --idea FILE` draws from
  such a file. The model names a form, a hero, an order and one sentence. Digits, numbers in words, words of chance, links and unknown ids are refused, and the whole idea with them.
- `scripts/method/drawing_gallery.py` builds `DEMO/graphic_gallery.html`: six saved forecasts, each in its form and as the river.
- Known limits: `ladder`, `clue`, `record` and `window` need a question in one part (only `delta` could take a chain). `window` does not understand "spring 2027" and shows no bar for it. A list that still
  names a case twice (joined before v0.4.9; `drawing.doubles`) gets no wall: that page keeps the river.

## harness-v0.3 (Step-E prompt judge-v3)

One pipeline for every model: **code does Steps A-D and F, the model does only Step E (judgement).** Code:
`src/implied/method/harness/`. Tests: `tests/method/test_harness.py`. Skill: `.claude/skills/forecast/SKILL.md`.

| step | who | what | module |
|---|---|---|---|
| A question | code (ticker) / model (free text, `QUESTION_SCHEMA`) | wording, rules, deadline from the market (`bank.question`) | `pack` |
| B market inputs | code | related live markets (siblings, same series, keyword), ladder interpolation, partition complement, bounds, default log-LRs | `market` |
| C base rate | code | `signals.base_rate.query`, own event excluded; the runner fills n, k, p0 and the query hash | `pack` |
| D news | code (GKG) / model (WebSearch, live arm) | dated items only | `pack`, `judge` |
| E judgement | model | which items count; a log_lr and a reason each; `accept_default` for market items | `judge` (Claude), `local` (ollama, branch forecast-local) |
| F record | code | q (`arithmetic`), L1, harness checks, the market-bound check, record, report | `assemble`, `page` |

## Rules that matter
- **Target excluded by default.** `snapshot.LiveView` raises `LeakError` on the target and its twins
  (`bank.twins.TwinIndex` over the whole snapshot, about 20 s once); listings drop them. `check_model_view` refuses a view that names the target next to its price.
  `--use-target-price` lets the price in (mode `forecast`, `market_price_seen` set). The report shows the price LAST.
- **The model never types a code number.** Market items: `accept_default: true` takes the code's log_lr; an override
  that equals the default is flagged and treated as accepted. `harness_checks` fails a record whose p0, n, prior, market
  claims, URLs or defaults differ from the pack.
- **Default log-LR (proposed, SMOKE).** Liquidity weight w in [0, 0.9] = spread x depth x age; implied items share a
  move W * (L_implied - logit p0), W = max w; **bound rule:** if p0 plus the defaults is outside the hard market
  bounds (ladder neighbours, one-sided rung, partition upper bound), the defaults reach the nearest edge. Added after the
  first live demo and before any benchmark run.
- **Bounds (D-92.5).** A q outside a hard market bound fails the record (`market_bounds`), unless an enabled item that the
  model sized itself pushes q that way and its reason contains the words "outside the bound". Bounds come from quotes: the
  easier rung's ask, the harder rung's bid, 1 - the sum of the others' bids; never under 0.005 (v0.3; v0.2 used mids).
- **Harness L1 rule (accepted, D-92.5).** A large update carried only by code-computed market items (the code's defaults; one
  registrable domain, kalshi.com) turns L1's `large_update_sources` failure into the warning `market_large_update`.
  Every other L1 check is unchanged.
- **Session finish.** `--stage finish` shows the target's price only after a valid record, and then refuses a changed
  judgement.
- **Web items** count only if the URL is in the run's retrieval log, dated <= as_of and not on the deny list.

## v0.4.9: nobody is counted twice
Two counts of past cases may name the same person by different years: "Churchill 1940, left in 1955" and "Churchill 1955". They were joined as two cases, so one forecast (Farage, A5) said 0 of 87 where about 50 were different people;
its start would be 1.8% and not 1.1%. Now they are one case if one of them says that it ended in the year of the other, and if no list holds the name twice (`counts.same_other_year`). A first, looser rule joined different terms of one prime minister; the reviewer found it.
Of the four stored forecasts with two joined lists one changes, from 87 to 52 cases (one name is still there twice, because its first entry gives no last year).
Saved forecasts stay as they are.

## v0.4.10: a start that points the right way
From the second Asia run: "Will Takaichi be out", 5%, had become the chance that she stays. A market that makes a step less likely stays a push now. It is never a start, and it sets no upper limit even if the model calls it "needed" (she stays if "Takaichi out" ends in No). "It asks exactly this" is only said of the question's own market; of any other start the page says that the AI model chose it.
Not repaired: the start still hangs on the model's choice of the closest market. A word check alone would also refuse good ones ("who wins the election" for "Labor forms government").

## v0.4.11: a web address is not a percentage
In web addresses a dash is written `%E2%80%93`, and the check for betting odds read "80%" there. In the third Asia run it threw away one good try (the military commission) and asked again, which cost one call.
In the big comparison of 24 December one try of one question (`KXUKCABOUT-BURNN28JAN01-MFAH`) carries the same false alarm. **That score stays as it is**: the rule was fixed beforehand, and a second look is not allowed. Nobody has worked out what the score would be without it.
Such codes are blanked now before the check. Percentages in the text beside them are still seen (`tests/method/test_harness_v411.py`).

## Local model modes
- `ollama:<name>` (default, arm L30+M): the code's news hits only; qwen3:30b-a3b does not search by itself in this mode.
- `ollama-think:<name>` (arm L30T+M): thinking on in the search rounds (at least 2 searches) and in the answer. About 6 minutes a forecast;
  no gain seen in skill-bench-2.
- `ollama-search:<name>` (arm L30S+M): searches as structured output, no thinking. Worse in skill-bench-2; an experiment.

## Daily data (`skill_data`)
`python -m implied.method skill-refresh [--dry-run]`, or `scripts\skill\refresh_skill_data.ps1 [-DryRun]` for a scheduled run. Code:
`skill_data.py`, tests: `tests/method/test_skill_data.py`. It writes only under `E:\priced-in-pc\skill_data` (`IMPLIED_SKILL_DATA`):

- `snapshots\<id>\`: one Kalshi pull and `news.json` (which news index, covered to when). The newest 3 stay, older ones move to `_old\`.
- `news\`: the skill's own GDELT files (every second 15-minute slot, last 21 days at the start) and ONE index that grows by a day per run;
  after 45 days a new index starts. A search filters on `first_seen < as_of`, so an older snapshot keeps its own view.
- Limits: 30 GB in all, and no download when E: has under 165 GB free (the pilot stops at 150 GB, so it keeps the priority).
- Polymarket is not read before 2027-01-04 (D-85).

`forecast` uses the newest skill snapshot by default, whatever its age (a warning above 30 h); `--snapshot new` pulls now. Every report
and command output shows the snapshot date. Benchmark snapshots have no `news.json` and keep the frozen news index.

## Scoreboard
Every `forecast` run (not the benchmark) appends one line to `skill_data\forecast_log.jsonl`. `python -m implied.method scoreboard` asks
Kalshi's public API for the answers still open, scores the resolved forecasts (Brier, log loss) against the outcome and next to the market
price at forecast time, and writes `DEMO\scoreboard.html`. Code and rules: `scoreboard.py`; tests: `tests/method/test_scoreboard.py`.
SMOKE until 30 different questions have resolved. Records that failed their checks, forecasts that saw the price, and forecasts finished
after the answer stay out of the headline numbers. Free-text questions: `--outcome <question id>=yes|no|void@<UTC time it became known>`, e.g. `=yes@2026-12-19T12:00Z`.

## Commands
    python -m implied.method scoreboard [--backfill DIR ...] [--outcome ID=yes@2026-12-19T12:00Z] [--offline]
    python -m implied.method skill-refresh [--dry-run]            # daily prices + news for /forecast
    python -m implied.method harness-snapshot                     # one live pull (public API, ~100 s)
    python -m implied.method forecast "<q>" | --ticker X  --model claude|ollama:<name> --mode live|comparison --out DIR
    python -m implied.method forecast --stage plan|choose|prepare|finish ...  # the /forecast skill (a session)
    python -m implied.method forecast --question-json eval/no_market/questions_v1.json --question-id nm1-us-shutdown --out DIR   # no market (WS-7e): L1 now, L3 at resolution
    python -m implied.method demo-page DIR/record.json --out page.html
    python scripts/method/rebuild_reports.py DEMO/forecasts_v04      # every page of a demo folder again from its saved files; old pages are kept
    python -m implied.method demo-index DIR... --out DEMO/index.html [--bench REPORT.md] [--local DIR...]
    python -m implied.method harness-bench draw|run|score --bank NAME [--arm A --max-runs N --resume]
    python -m implied.method trace-review DIR [DIR2] --out trace.html   # side by side, notes per step (not a score)

`IMPLIED_HARNESS_ROOT` makes two worktrees share one snapshot and bench folder.

## Benchmark (SMOKE)
`harness-bench`: 20 hidden-price tasks drawn once (seeded, frozen and hashed before any run) from one snapshot; thin or
middle liquidity, non-sports, D-54 clean, at least one related market, disjoint from the pilot's pulls 1-3 and M5 (read
with `git show origin/method-pilot-launch:...`), one task per series. Arms S+M, S, P, BR, S+M-GKG, L30+M, L8+M, L30S+M (local, at least 2
searches forced). `draw --seed --disjoint-from` makes a second bank; `score --bank A B` pools them. Score:
KL(crowd price at as_of || q), paired cluster-bootstrap 95% CIs; leak-flagged runs apart. Report: `eval/skill_benchmark/`.

## Trace review (WS-10b; NOT a scoring tool)
`trace-review` puts one or two run folders side by side (Sonnet vs a local model, or two dates): a summary (model, p0,
q, L1), the evidence items with log_lr and reason, then every step (prompt, model text, tool calls and results, the
Step E answer). Each step has a note box; "Download notes" saves them to one local JSON file and "Load notes" reads it
back. The page is self-contained (a CSP blocks every load). Folders inside the sealed store, and records the seal
classifies as sealed, are refused. The think-tank page (WS-10a) is `demo-page`: sliders for every log_lr and p0, an
on/off switch per item, q recomputed in JS that is tested against the Python arithmetic.

## v0.4.12: a price one sentence after the market's name
A fresh fact checker read all 30 Sonnet transcripts of the frozen batch by eye. In one, on contempt of Congress, a search summary said: "A Kalshi-based market asked whether the House would hold anyone in contempt before January 1, 2027. It showed about 47% for that window". The odds check (v0.4.5 to v0.4.11) looked for the market's name in the same sentence only and missed it. Now the sentence before counts too, if the number's own sentence goes on about it. Run again over the 30 transcripts of the batch and the 117 of the pages in `DEMO`, the new rule finds this case and nothing else new. The big comparison and its repeat use v0.4.10 and keep the old check.

## v0.4.13: the subject's own record, and what became of a refused count
Rule, weight and reasons: `OWN_RECORD.md` (the weight was written down before any number was seen).
- **Own record** (`counts.check_own`, `with_own`). When the same actor has done the same thing in at least two periods, the model gives the dates of the acts; code cuts the time into periods as long as the time that is left,
  checks every date on a page that it opened itself, and counts. The start then lies halfway between this record and the start without it. The saved start keeps the other one whole (`without`), L1 works both out again, and the
  page shows the record as the first step (`explain.own_step`). The judge is told that these acts are already in the start.
- **Still refused:** the years or months of one thing in `counts`, a thing that never happened or happened once, and figures that come on fixed days (monthly prices, yearly targets).
- **Refused counts are on the page** (`pack["refused_counts"]`, `counts.lost`), each with its own sentence and the reason in plain words.
- **One count of two searches** is halved only if the other search looked and says that it found nothing (`counts.unconfirmed`). If the other count was refused, or its reply was empty or broken, the one count stands alone, is weak, and the page says which it was.
- It repairs faults that a reader can see. Nobody has shown that forecasts got better.

## v0.4.14: repairs after the code check of 27 December
The faults are numbered in `docs/reviews/CODE_CHECK_dec27.md`. No weight and no rule of the sums changed. Other searches and starts can come out, because fewer tries are thrown away for nothing.
- **Odds scan** (F4, F5): a price of a thing, a rate beside the question's own threshold and the title of the next link are no odds; "Forecast: 40%", "the chance of ... at 40%", and sentences with a month or "Above" in them are seen.
  Still read wrongly: a growth rate in a title that also says "Odds", and a chance of something near the question (a recession, for a question about growth).
- **The checks and the top of the page agree** (F6): odds seen by any run behind the forecast are named in both.
- **Said on the page now:** how many of the three answers failed (F7); that the choice of markets could not be read, after one more try, which uses up the one repair of the run (F9); how far the news goes, or that there was none (F11).
- `link_market` refuses a forecast that failed its checks, and keeps the warning about odds (F8). A finished v0.4 session cannot be changed, with or without a comparison market (F14).
- Two lists that name a case only by its date ("Q1 2026") count it once (F10). A log line cut in the middle no longer takes the next one with it (L11), and a price download that ends early is refused (L12).
