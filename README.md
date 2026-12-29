# Priced In: forecasts you can argue with

Ask a yes/no question with a deadline. The tool returns a probability **and every step that led to it**, so you can find the step you disagree with, change it, and see your own number.

**[▶ Open a live example](https://junlogic.github.io/priced-in-forecaster/demo/darwin-port.html)** — *Will Australia move to end a Chinese-owned company's lease of Darwin Port?*

[![Top of a forecast report: the question, the answer of 10%, and a warning about what the forecast may have missed](docs/img/report-top.png)](https://junlogic.github.io/priced-in-forecaster/demo/darwin-port.html)

![The sum behind the forecast: a starting point of 15%, then three pieces of evidence, giving 10%](docs/img/report-steps.png)

## How it works

```mermaid
flowchart LR
    Q[Question] --> C[Code:<br/>similar past cases,<br/>related market prices,<br/>dated news]
    C --> J[AI model:<br/>which evidence counts,<br/>and how strongly, in words]
    J --> S[Code:<br/>does the sums,<br/>refuses rule-breaking results]
    S --> R[Report you can<br/>open, dispute, recalculate]
```

The model never writes the final number. When a question has its own market, that price is hidden from the model and searches are scanned for leaked odds.

## What I found

Most of these are negative results. They are reported as measured.

| Question | Answer | Evidence |
|---|---|---|
| Do related market prices help a model? | **Yes.** | Pre-registered, 869 tasks from 287 events: loss cut by 0.047 (KL), 95% interval 0.024 to 0.072. A memory check was flagged, so only this with/without comparison is interpreted. |
| Did training a small model (SFT, reinforcement learning) beat simple methods? | **Not shown.** | Locked test, 460 later questions, opened once. Brier (lower is better): trained 0.229, untrained with a two-number correction 0.219, logistic regression 0.195. |
| Does it beat prediction markets? | **No.** | On the 274 test questions with a price: market 0.109, our trained model 0.224. |
| Is the explainable version more accurate than the older one? | **No clear difference.** | 69 questions over two frozen comparisons: -0.011 (KL), 95% interval -0.045 to 0.025. |

The full account, including each failure: **[one page](docs/WRITEUP_v2_ONE_PAGE.md)** · [longer write-up](docs/WRITEUP_v2.md).

## How the results were kept honest

- Rules, data splits and code were fixed in git **before** a result was opened.
- Test sets were opened a limited number of times, and code counts the looks ([looks.py](src/implied/outcome_model/looks.py)).
- A model sees only what was knowable on the forecast date; tests plant a fact from the future and check that it is caught.
- Intervals resample whole events, because ten questions about one election are not ten independent lessons.

## Where to look in the code

| Part | What it does |
|---|---|
| [`src/implied/logic/`](src/implied/logic) | Bounds that market prices force on an event, by linear programming |
| [`src/implied/forecaster/`](src/implied/forecaster) | Leak-proof task executor; SFT and GRPO training |
| [`src/implied/method/harness/`](src/implied/method/harness) | The staged forecaster and its report page |
| [`tests/`](tests) | The test suite, run in CI on Python 3.11 and 3.12 |

**Stack:** Python, PyTorch / Transformers / TRL / PEFT, SQLite, linear programming, Claude and local models through Ollama.

## Try it in two minutes

No account, network or GPU needed. This runs the older, market-only engine on made-up example prices:

```bash
python -m venv .venv && source .venv/bin/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
implied demo
```

To make real forecasts, see [the usage guide](docs/USAGE.md).

## Who built it

[Arjun Kapoor](https://github.com/JunLogic), as an experimental student project. I directed AI coding agents (Claude Code and Codex), which wrote most of the code; separate AI sessions reviewed it and could block a release. [T4techdev](https://github.com/T4techdev) collaborated on reviews and parts of the model-test code.

## About this repository

This is a clean snapshot of a private working repository. Its history, work logs and bulk market and news data are left out, so some documents mention commits, branches or files that are not here, and the timing of the pre-registrations cannot be checked from this copy.

Forecasts are experiments, not advice, and nobody named in them has endorsed them. MIT licence.
