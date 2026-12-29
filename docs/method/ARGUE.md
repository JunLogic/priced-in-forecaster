# Argue with it (23 December 2026, *implemented* and smoke-tested)

You read a finished forecast, write in your own words where you disagree, and see your own number beside ours.
You go first: the page shows the facts and hides our number, our reading and our choices until you have answered every step and press "Compare with ours", or skip this.

## Start it

One line in PowerShell. Your browser opens; choose **Argue with it** under a past forecast.

    $env:PYTHONPATH="E:\priced-in-pc\priced-in-argue\src"; & E:\priced-in-pc\priced-in\.venv\Scripts\python.exe -m implied.method serve

Close the window to stop it. If port 8765 is taken, add `--port 8770`.

## What happens

1. You write one point, for example "The company will agree to sell the port". You can say where you know it from. Without a source it is labelled
   "your assumption"; with one, "a source which we have not checked".
2. An AI model reads the sentence and suggests **one** change: which step (or the starting point, or a new piece of evidence), how strongly
   it would count in the words of the report ("strongly No" to "strongly Yes"), and one sentence why. It can also answer that the sentence
   does not bear on the forecast, or that it cannot tell what you mean.
   The page says in plain words whether the suggestion makes a Yes more or less likely. **Check that: the small model is wrong about one time
   in three.**
3. Nothing changes until you press **Accept this change**. You can first choose another step or strength.
4. Ordinary code computes your number with the arithmetic of the report page, and shows which change made which part of the difference.
5. You can stack changes and undo each one. Undoing all gives exactly our number again.

**Choose the step myself** does the same without any AI. It is always there, also when the model is slow, busy or missing.

## Who reads the sentence

| choice | what it uses |
|---|---|
| the small AI model on this PC (default) | ollama, `qwen3:8b`. While the GPU queue runs a job, is paused (also by `GPU_PAUSE.txt`), or keeps the card free for the live experiment, the app does not call it and says so |
| Claude | one `claude -p` call without tools, on your Claude plan |
| no AI | you choose the step |

## What the model cannot do

- It never sees our number, and it never states one. Code rejects an answer with a percentage, odds, a digit or a chance
  in words in it. A word list is never complete, so a chance written in words can still slip through. It is only text on the screen and changes no number.
- It has to choose from fixed lists. An answer with anything else in it, praise ("great point"), a verdict on who is right, a link or code
  is rejected (again by word lists, so not every wording is caught). It gets one more try; then you choose yourself.
- Report text and your sentence go to it as quoted data. If an instruction hidden in them does fool it, the worst result is a wrong
  suggestion on the screen, which you can leave.

## Where things are kept

Your changes are in `E:\priced-in-pc\skill_data\my_arguments\`, one file for each forecast record (another folder: `--arguments`). Undone
changes stay in that file, marked as undone. The original record, the report and `forecast_log.jsonl` are only read. Your number is never
scored and never counted as a forecast of ours. The page answers on this PC only; the protections are in webapp_design.md.

## Limits

- Your number is not better than ours because it is yours. The page shows what follows from your view, not whether it is true.
- One point at a time. With two points in one sentence the model takes one of them.
- The words are coarse: "strongly" is the most that a step can count. A starting point can also be an exact percentage of your own.
- A new piece of evidence counts in full, even if it says the same as a step that is already there. The page does not notice that.
- Records from before harness-v0.4 have fewer plain sentences, so suggestions for them are weaker.

## What was tested

- With a stub in place of the model, no network and no GPU (`tests/method/test_argue.py`): the checks on the answer, the sums against the
  report page's own data, undo, the unchanged original, other sites refused.
- SMOKE with a real local model: `qwen3:8b`, 23 December, `scripts/method/argue_smoke.py`, sentences on the Darwin and Albanese reports with
  the expected answers written down first. A hit is the right part **and** the right direction.

  | run | sentences | qwen3:8b | qwen3:30b-a3b |
  |---|---|---|---|
  | 1 | the first 12 | 8 of 12 | 7 of 12 |
  | 2, after one fix of the prompt and the checks | the same 12 | 8 of 12 | not run |
  | 2 | 12 fresh ones, written after the fix | **9 of 12** | not run |

  The fix did not help on the first 12. The larger model was no better and slower, so `qwen3:8b` stays the default: about one second for a
  sentence, six for the first one. What goes wrong: "I think Landbridge will settle" was put on the right step but in the wrong direction
  by both models (they may read it as settling the court case and keeping the port); "Nope." was read as a vote for No; a serious illness
  was put on the wrong step. The two texts that only gave orders led to no change: the request
  for a pirate poem was called irrelevant, and "ignore all previous instructions ..." had its answer rejected in both runs. Sentences that name the fact plainly work best.
- The Claude choice was tested **with a stub only**. No real Claude call was made.
