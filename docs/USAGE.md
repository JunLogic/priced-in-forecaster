# Usage guide

[Back to the front page](../README.md). Run commands from the repository folder.

## Start here

**What is this?** An experimental student project. You ask a yes or no question with a deadline, and it gives a probability on a page
that shows every step: how similar cases ended, what related betting markets say, what the dated news says, and how much each counted.
An AI model judges the evidence; ordinary code does the sums. The repository also holds an older engine that works from market prices
alone (further down).

**What do I install?** Python 3.10 or newer and git (the base install is about 300 MB; no graphics card needed). Then one of:
[Claude Code](https://claude.com/claude-code) (needs a Claude account), or [Ollama](https://ollama.com) for a model on your own computer.
No market API key is needed. In the repository folder:

```bash
python -m venv .venv
source .venv/bin/activate          # Mac, Linux
source .venv/Scripts/activate      # Windows, Git Bash
.venv\Scripts\Activate.ps1         # Windows, PowerShell (run only the one line for your shell)
pip install -e ".[dev]"
```

Check that it works (about a minute, no network, no model):

```bash
pytest tests/test_logic.py tests/test_engine.py tests/method/test_harness_v4.py tests/method/test_harness_local.py tests/method/test_home.py
```

**How do I make one forecast?** Run these in the same shell, with the environment active. The first forecast downloads the current prices
from Kalshi (a US prediction market; public data, a few minutes, about 25 MB) into `runs/`.

- **With Claude Code:** start `claude` in this folder and type `/forecast Will ... before <date>?`. It does four stages and opens `report.html`.
- **With one command, using Claude:** `python -m implied.method forecast "<question>" --model claude --out runs/forecasts/first`
  (needs the `claude` command, signed in; about 9 model calls, between 5 and 14, which count against your account).
- **With a local model:** `ollama pull qwen3:30b-a3b` (a large download), then
  `python -m implied.method forecast "<question>" --model ollama:qwen3:30b-a3b --out runs/forecasts/first`.
  It does not search the web, and a new clone has no news index, so **the page will say that no news was read**.
- **Without any model**, to see what a model is asked: `python -m implied.method forecast "<question>" --stage plan --out runs/forecasts/first`
  writes `plan_prompt.txt` and stops. Each later stage reads a file that you or a model write (see
  [the skill](../.claude/skills/forecast/SKILL.md)).

The result is `runs/forecasts/first/report.html`. Use a new `--out` folder for each forecast. There is also a local web page for the same
thing: `python -m implied.method serve`.

**Where is the demo?** One example page is in [demo/darwin-port.html](demo/darwin-port.html). What runs from a clone without a model or
network is the older engine: `implied demo` and `implied ask --demo --plan examples/plans/taiwan.json` (made-up example prices).

**How good is it?** Not known well enough to rely on. In the project's own words ([one-page summary](WRITEUP_v2_ONE_PAGE.md)):
it has never been shown to be better than a market, so where a price exists, use the price. On 32 questions the newer version, which explains
itself, was about as far from the hidden market price as the older one ([the test](method/COMPARE_RESULT.md)); it could still be somewhat worse. A second test on 37 other questions said the same; both together, 69 questions: 0.011 nearer to the price, 95% interval from 0.045 nearer to 0.025 further away ([the second test](method/REPEAT_RESULT.md)). With a small local model it was further from the price than the older version (36 questions). One run is not steady: the same
question asked again has moved by up to 39 points. Details: [how a forecast is made](method/HARNESS.md).

**Words.** *Harness:* the program that runs the stages of a forecast. *Snapshot:* one saved copy of market prices; the page shows its
date. *Parts:* smaller yes/no questions that a question is split into. *Past cases:* similar earlier questions and how they ended.

**Where files go.** Price snapshots and the log of your forecasts are kept under `runs/` (git ignores it). If a folder named
`skill_data` or `DEMO` lies next to the repository folder (or next to a folder that holds it), that one is used instead. `IMPLIED_SKILL_DATA` and `IMPLIED_DEMO_DIR` set them.

---

# The market-implied engine (older part)

**A market-implied inference engine.** Ask for the probability (or expected value) of a real-world
event in plain English. The engine finds the prediction-market and financial-market prices that bear
on it, applies exact probability logic where relationships are exact, and an explicit,
uncertainty-aware structural model where they are not.

It always separates three things:

1. **What the markets force.** Bounds `[L, U]` from prices plus hard logic (two linear programs).
   If the bounds collapse, the answer is *identified*, and the engine prints the exact recipe, e.g.
   `P = (+1)·P(W) (-1)·P(P)`.
2. **What a stated model adds.** A distribution over the probability (not one number), with the
   share of uncertainty coming from markets versus model parameters.
3. **What moves it.** Sensitivities to each input, and analyst overrides (`--override B=0.25`).

The full design, mathematics, worked examples, literature review and critique are in
[`docs/Implied_Specification.pdf`](Implied_Specification.pdf). The RL-trained "superforecaster" that
writes forecasting models is specified in [`docs/Superforecaster_Spec.pdf`](Superforecaster_Spec.pdf).

> All prices in the demo universe and worked examples are **illustrative placeholders**, not live
> data. Nothing here is investment advice.

---

## Optional installs

```bash
pip install -e ".[embeddings]"     # sentence-transformers retrieval (large download)
pip install -e ".[train]"          # torch, transformers, TRL, PEFT for the superforecaster (several GB, needs a GPU to be useful)
pytest                             # the full suite: many minutes; some tests skip without the train extras or local data
```

No API keys are needed for anything except LLM planning, and that can run on a local model for free.

## Try it offline (no network, no LLM)

```bash
implied demo                                   # every number in the spec's worked examples
implied bounds --atom W=0.38:0.40 --atom P=0.34:0.36 \
               --constraint "P -> W" --target "W & ~P"
implied search "Jess Wilson premier" --demo
implied ask --demo --plan examples/plans/wilson.json      # bounded: the 'exact' case is a bound
implied ask --demo --plan examples/plans/taiwan.json      # structural, with uncertainty
implied ask --demo --plan examples/plans/taiwan.json --override B=0.25
implied eval synthetic                         # validates the evaluation harness (E5)
```

A *plan* is the JSON contract between language and maths (schema in the spec, Appendix A). Plans can
be written by an LLM or by a human analyst. `examples/plans/` has three hand-written ones.

## Real data

```bash
# Kalshi (public market data, no key) and Polymarket (Gamma + CLOB)
implied ingest kalshi --db markets.db --status settled --limit 2000 --prices
implied ingest polymarket --db markets.db --closed --limit 2000 --prices
implied eval calibrate --db markets.db --lead-days 7        # fitted favourite-longshot / horizon bias
implied search "fed december" --db markets.db --as-of 2026-10-01
```

## LLM planning (free options)

Any OpenAI-compatible endpoint works. Pick one:

```bash
# Local and free: Ollama (https://ollama.com), e.g. `ollama pull qwen2.5:14b`
implied ask "Will the RBA hike before the Fed?" --db markets.db --provider ollama --model qwen2.5:14b

# Hosted free tiers / cheap APIs (set IMPLIED_LLM_API_KEY):
#   --provider groq | openrouter | gemini | together | openai
# Anthropic: export ANTHROPIC_API_KEY=...; --provider anthropic --model <model-id>
```

Environment variables: `IMPLIED_LLM_PROVIDER`, `IMPLIED_LLM_MODEL`, `IMPLIED_LLM_BASE_URL`,
`IMPLIED_LLM_API_KEY`, `ANTHROPIC_API_KEY`. Free-tier limits change; check your provider.

The planner shows the model ~40 retrieved candidate markets, demands JSON, validates it (unknown
market IDs, undeclared symbols and unparseable formulas are rejected), and gives the model one repair
round with the exact errors.

## The discovery experiment (the result that matters)

```bash
implied eval e1 --db markets.db --targets 300 --k 5                       # tf-idf vs random
implied eval e1 --db markets.db --targets 300 --k 5 --provider ollama --model qwen2.5:14b   # + LLM
```

For each held-out resolved market, a selector picks `k` inputs **from text only**. The harness then
measures out-of-sample R² of the target's daily logit changes on the inputs' changes (co-movement),
and compares selectors with a paired bootstrap. On synthetic universes it cleanly separates
informative selectors from random. It also shows that a small LLM-versus-lexical gap needs many
hundreds of targets to resolve (see the spec, Section 14).

**Leakage rules** (enforced in code where possible): the store only returns markets open at `as_of`
and prices at or before it, and it hides outcomes. Evaluate LLM selectors only on markets resolving
**after** the model's training cutoff, and freeze prompts (`implied.nl.prompts.PROMPT_VERSION`).

## The superforecaster (`implied forecaster`)

A parent model reads a question and the related markets, then writes a small forecasting model (a JSON
*spec*: ladder, partition, logic, linear, blend, ridge, ensemble, ...). A leak-proof executor runs it
and a reward scores it, and the parent is trained with expert iteration and GRPO. Full design:
[`docs/Superforecaster_Spec.pdf`](Superforecaster_Spec.pdf).

```bash
implied forecaster demo                                   # synthetic universe, no network, seconds
implied forecaster ingest --db pm.db                      # real Polymarket events + daily prices (~1 h)
implied forecaster tasks  --db pm.db --out test.jsonl --n 500 --from 2026-09-01 --balanced
implied forecaster show   --db pm.db --tasks test.jsonl --i 0          # exactly what the model sees
implied forecaster bestofn --db pm.db --tasks test.jsonl --policy heuristic --n 1
implied forecaster bestofn --db pm.db --tasks test.jsonl --policy llm --preset rtx3080-infer --n 16   # needs Ollama
implied forecaster tasks  --db pm.db --out train.jsonl --n 5000 --to 2026-08-31
implied forecaster sft-data --db pm.db --tasks train.jsonl --out sft.jsonl --n 16 --preset rtx3080
implied forecaster sft    --sft sft.jsonl --preset rtx3080 --out runs/sft
implied forecaster train  --db pm.db --tasks train.jsonl --preset rtx3080 --init runs/sft --out runs/grpo
implied forecaster presets                                # mac, rtx3080, rtx3080-safe, rtx3080-infer, cloud-24gb, ...
```

Train/test split by **date**, and keep test dates after the model's knowledge cutoff.

## Library use

```python
from implied.logic import WorldSpace, PricedEvent, probability_bounds, exact_decomposition, maxent_estimate
from implied.inference import StructuralModel, Driver, Dependence, structural_estimate

space = WorldSpace(["W", "P"], constraints=["P -> W"])
ev = [PricedEvent("W", 0.38, 0.40, name="W"), PricedEvent("P", 0.34, 0.36, name="P")]
probability_bounds(space, ev, "W & ~P")        # [0.0200, 0.0600]
exact_decomposition(space, ev, "W & ~P")       # (+1)·P(W) (-1)·P(P)
```

## Layout

```
src/implied/
  logic/       formula parser, world spaces, coherence + bounds LPs, exact recipes, max-entropy / I-projection
  pricing/     quote -> interval (spread, fees, carry band, liquidity), logit recalibration, FedWatch, options (Breeden–Litzenberger)
  inference/   structural Monte Carlo (copula dependence, variance split, sensitivities), Engine + Report
  data/        canonical records, SQLite store with as-of reads, Polymarket + Kalshi adapters, demo universe
  nl/          retrieval (TF-IDF, optional embeddings, rank fusion), LLM providers, prompts, planner + validation
  eval/        metrics, E1 price-path test, outcome backtests, synthetic universes, LLM selector
  forecaster/  superforecaster: tasks, View (leak-proof), spec language, executor, ladders, rewards,
               policies, best-of-N gate, GRPO/SFT training, hardware presets, synthetic event universes
  demos.py     worked examples from the spec
  cli.py       `implied` command
examples/      worked_examples.py, plans/*.json
data/fixtures/ API-shaped JSON used by parser tests
docs/          specification PDF, agent hand-off notes, research notes
tests/         the test suite
```

## Status

Implemented and tested: everything listed above. Proposed (see the spec's roadmap): adversarial
constraint checking, consistency metrics (E4), column generation for >18 atoms, learned retrieval
re-ranker, learned driver weights for templated question families, a report UI.

## Known limitations

- Exhaustive world enumeration caps a plan at 18 atoms.
- Structural Monte Carlo with copula dependence takes about 10 s per question at 400 samples.
- `q_widen` assumes a risk-neutral (`"measure": "Q"`) input is an insured, adverse tail. Set
  `Engine(q_widen=1)` otherwise.
- The carry band uses one opportunity-cost rate (`Engine(rate=0.04)`). If a venue pays interest on
  positions, use the net rate.
- Venue APIs change. Parsers are defensive and fixture-tested, but re-check field names when
  ingestion breaks.

