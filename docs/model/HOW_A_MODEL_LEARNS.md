# How a model learns: the page and how to rebuild it

Page: `E:\priced-in-pc\DEMO\how_a_model_learns.html`. One file, opened with a double click, no internet needed.
It teaches training from first principles to a reader with first-year mathematics and no programming.

Rule of the page: nothing is mocked up. No measured number is typed into the text. `page.html` holds marks such as
`{{n:main.weights|int}}`, and `build_page.py` fills them from the stored results. A mark that nothing fills stops the build.

## Files

| File | What it does |
|---|---|
| `scripts/learn/prepare_titles.py` | collects varied question titles from `kalshi.db` (read-only) and sets whole series aside as held-out titles |
| `scripts/learn/tiny_transformer.py` | the network and its training, one commented file, written to be read beside the page |
| `scripts/learn/train_film.py` | trains it and stores samples, loss, weights and inner views at 26 moments from step 0 |
| `scripts/learn/measure.py` | `tiny`: count tables, the step by hand, attention, neighbours, copies. `qwen`: reads the stored logs of the big model; `outcome`: the results of attempt 4 |
| `scripts/learn/build_page.py` | puts numbers, weights, text and drawings into one HTML file |
| `scripts/learn/page/` | text (`page.html`), style (`page.css`), the network in JavaScript (`engine.js`), drawings and controls (`page.js`) |
| `tests/test_learn_page.py` | no outside loads; numbers equal the stored ones; the network in the page calculates like the Python one |

Stored outputs: `E:\priced-in-pc\model_data\learn\` (`titles.json`, `main\`, `memorise\`, `measured_tiny.json`, `measured_qwen.json`).

## Rebuild

In PowerShell, with `$py = "E:\priced-in-pc\priced-in\.venv\Scripts\python.exe"` and `$env:PYTHONPATH = "<worktree>\src"`, from the worktree:

```powershell
$out = "E:\priced-in-pc\model_data\learn"
& $py scripts/learn/prepare_titles.py --out "$out\titles.json"
& $py scripts/learn/train_film.py --run main --out "$out\main"          # 2 minutes on the GPU: through the queue, see GPU_QUEUE.md
& $py scripts/learn/train_film.py --run memorise --out "$out\memorise"  # the twin; about 35 minutes on 5 processor threads
& $py scripts/learn/measure.py tiny --out "$out\measured_tiny.json"
& $py scripts/learn/measure.py qwen --out "$out\measured_qwen.json"
& $py scripts/learn/build_page.py --out "E:\priced-in-pc\DEMO\how_a_model_learns.html"
& $py -m pytest tests/test_learn_page.py
```

After a change of text or style, only the last two lines are needed. A new training run on another device gives slightly
different samples and losses. The text follows the numbers, but read the sentences around them again.
Set `CUDA_VISIBLE_DEVICES=-1` to train on the processor, outside the queue.

## What the data may contain

- Titles only, no prices and no results. Left out: the D-54 list, sealed and TUNE events, sports, and events opened on or after 1 December 2026.
- A title pattern counts at most twice and a series at most 80 times, so that ladders of near-equal questions don't fill the data.
- Models C2 to C5 had their one registered look on 23 December (D-98). The page shows those results.

## Attempt 4 (outcome training), filled on 23 December 2026

The part with `id="outcome-runs"` shows the stored tuning results. `measure.py outcome --out "$out\measured_outcome.json"` reads the ledger and the
`done.json` files (it takes no look and opens nothing of the test). Run it again, then `build_page.py`, when seeds 1 and 2 of G2 are scored: the chart then shows the mean of the
seeds and the text says how many there are. The build stops if a result no longer fits the words. The final test was opened once on 24 December 2026. Its part has `id="final-test"`; `build_page.py` reads `docs/model/TEST_RESULT.json` directly and stops if the words no longer fit.
