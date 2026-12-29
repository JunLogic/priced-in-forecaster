---
name: forecast
description: Forecast a yes/no question (free text, or a Kalshi ticker/URL) with the harness. You break the question into parts, pick the prediction markets that matter and judge the evidence; code finds prices, past cases and news, does the sums and writes a report that explains the answer in plain English. Use when the user types /forecast <question> or asks for a probability on a question.
---

# /forecast (harness-v0.4.14)

The user gets a page they can read without knowing this project: the chance, why, how it was built up, and what the betting markets say. You do the
thinking and write the sentences. Code does the looking up and the arithmetic, so the number always follows from the steps on the page.

There are four stages. Each one prints which file to read, which file to write and the next command. The files it tells you to read
(`plan_prompt.txt`, `choose_prompt.txt`, `prompt.txt`) are your full instructions for that stage, including the JSON to write.

## Setup
Work from the repository folder. `py` below means the Python of its `.venv`: `.venv\Scripts\python.exe` on Windows, `.venv/bin/python` on a
Mac or Linux (see README "Start here" to make it). If this folder has no `.venv` and `..\priced-in\.venv` exists, use that one. First set
`PYTHONPATH` to this folder's `src` and `CUDA_VISIBLE_DEVICES` to `-1` (PowerShell: `$env:PYTHONPATH = "$PWD\src"; $env:CUDA_VISIBLE_DEVICES = "-1"`).
The commands that the program prints start with `py -m`: put the same Python there.
`<out>` is a new folder: `..\DEMO\forecasts\<short-name>` if `..\DEMO` exists, else `runs\forecasts\<short-name>`.

## 1. Plan: what has to happen?
    py -m implied.method forecast "<question>" --stage plan --out <out>
For a Kalshi ticker or URL use `--ticker <TICKER>` (the last part of the URL, upper case) instead of the question. The command prints the date
of the price snapshot; tell the user. Prices are refreshed once a day. If the question turns on the last day's news, or the snapshot is older
than 30 hours, add `--snapshot new` (about 2 minutes).

Read `plan_prompt.txt` and write `plan.json`. Break the question up when YES needs one thing and then another, or can come about in different ways.
Leave it whole when the parts would only be guesses. Name the people, parties and organisations in full: code searches the markets for them.

## 2. Choose: which markets and past cases matter?
    py -m implied.method forecast --stage choose --out <out>
Read `choose_prompt.txt` and write `choice.json`. You see titles and rules, no prices and no outcomes, so that the choice cannot
be bent towards an answer. If a market asks the user's own question, list it under `same_question`; if it asks the exact opposite, under `opposite_question`. It stays hidden
and becomes the comparison at the end. The program has already set aside markets with similar wording (ids `h1`, `h2`, ...): say which of them really ask the question. If none does, there is no comparison.

For every market you pick, say what it shares with the question, what a Yes there would change, and which way (`shared`, `link`, `if_yes`). If you cannot, leave it out: no market is better than one that has nothing to do with it.

## 3. Judge: what does the evidence mean?
    py -m implied.method forecast --stage prepare --out <out>
Code now reads the prices of your choice, counts the past cases and searches the news. From here on the plan and the choice are fixed.

If a part has no good comparison, the command first asks for a count: read `count_prompt.txt`, find a page that lists or states past cases of the same kind, write
`count.json` and run the same command again. Count whole terms or periods that are about as long as the time left, from the page and not from memory. Code
opens the page and checks. If there is no honest count, leave `counts` empty. If the same actor has already done the same thing at least twice, give the dates in `own_records`:
code makes the periods, and this record gets half of the say. A count that is refused is shown to the reader with the reason.

Then read `prompt.txt`, search the web for the latest reports as it describes, and write `judgement.json`.

What makes a good judgement:
- Go to the outlet that did the reporting. If all you find is a site that repeats others, look once more for the original.
- Ask of each item: would I expect to see this if the answer were NO? If yes, it says little.
- A price moves its part towards what it suggests. If a part starts at 34% and a price says 50%, that is a push up, even if 50% sounds low.
- Say which answer each item makes more likely (`towards`), and check that the sentence and the sign of the number say the same. The program refuses an item that contradicts itself.
- You cannot see when a price last moved, so do not write that it moved, or did not, before some event.
- Write each sentence for someone who has not followed the topic. Leave the overall chance out; code works it out from your steps.

`pack.json` holds no hidden price until the forecast is finished, but the price snapshot on this PC does. Do not look the price up there or anywhere else.

Search for reports of what happened, never for odds, chances or predictions. A search summary can still show betting odds on the question. Then add `"saw_odds": "<what it said>"` to
`judgement.json`: the page tells the reader. Nobody else can see your searches, so this is the only trace of it.

## 4. Finish
    py -m implied.method forecast --stage finish --out <out>
If a check fails, it says which one and why. Correct `judgement.json` and run it again. Once the record is valid, the market's price is shown
and the forecast is final.

This is one run, and one run is not steady: the same question asked again has moved by up to 39 points. If the number matters, run the headless command below, which asks three times.

Open `<out>\report.html` for the user. Tell them in a few sentences: the chance, the main reason, what is weakest about it, and how it compares with the
market that asks the same question, if there is one. A single forecast proves nothing about skill, and the market price is a comparison, not the truth.

## Other uses
- Without a session: `py -m implied.method forecast "<question>" --model claude --out <out>` runs all steps with Sonnet. It counts past
  cases twice and judges three times, and the page shows the middle answer and the other two (about 9 model calls, between 5 and 14 with corrections, and one more
  for each run whose searches showed betting odds on the question; `--votes 1` for a single run). If you know the Kalshi market that asks the question, add `--compare-with <TICKER>`: it is hidden and shown at the end. `--model ollama:qwen3:30b-a3b` uses the local model; instead of the web it searches the project's own news index, and without one it reads no news.
- `--harness v0.3` runs the previous version, for comparisons.
- Every finished forecast is added to `forecast_log.jsonl` in the `skill_data` folder (`..\skill_data` if it exists, else `runs\skill_data`). To show how
  earlier ones turned out, run `py -m implied.method scoreboard` and open the `scoreboard.html` whose path it prints (in `DEMO`). Quote its label and the number of resolved questions with any score.
