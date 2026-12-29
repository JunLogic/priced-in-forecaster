# How to run it: the commands you will need

*Windows PC, PowerShell. Each block runs on its own. The checkouts are folders under `E:\priced-in-pc\`.*

Shared setup line (use it in front of the Python commands below; change the folder to the checkout you are in):
```powershell
$env:PYTHONPATH = "$PWD\src"; $env:CUDA_VISIBLE_DEVICES = "-1"; $py = "E:\priced-in-pc\priced-in\.venv\Scripts\python.exe"
```

1. **Open the demo** (6 Claude forecasts, 2 local ones, the benchmark table):
```powershell
powershell -ExecutionPolicy Bypass -File E:\priced-in-pc\DEMO\open_demo.ps1
```

2. **Make a forecast with Claude, inside Claude Code** (Claude does the judgement step in the session): open Claude
   Code in `E:\priced-in-pc\FORECAST` and type
```text
/forecast Will the RBA cut the cash rate at its February 2027 meeting?
```

3. **Make a forecast with the local model** (about 5 minutes with qwen3:30b-a3b; `ollama:qwen3:8b` takes about 25 s).
   Ollama must already be running.
```powershell
powershell -ExecutionPolicy Bypass -File E:\priced-in-pc\forecast.ps1 "Will the RBA cut the cash rate at its February 2027 meeting?" -Local
```

4. **Turn a forecast into its interactive page** (sliders for every weight; q recomputes):
```powershell
& $py -m implied.method demo-page E:\priced-in-pc\DEMO\forecasts\my_local\record.json --out E:\priced-in-pc\DEMO\forecasts\my_local\report.html
```

5. **Compare two runs step by step** (notes per step, saved to a JSON file you download; not a score):
```powershell
& $py -m implied.method trace-review E:\priced-in-pc\DEMO\forecasts\d1_home_sales E:\priced-in-pc\DEMO\forecasts\local_d1_home_sales --out E:\priced-in-pc\DEMO\traces\d1.html
```

6. **Re-score the benchmark** (no model calls; writes the table again; in the old checkout on purpose, because the benchmark was made with harness-v0.2):
```powershell
cd E:\priced-in-pc\priced-in-skill; $env:PYTHONPATH = "$PWD\src"; $env:IMPLIED_HARNESS_ROOT = "$PWD\runs\harness"; E:\priced-in-pc\priced-in\.venv\Scripts\python.exe -m implied.method harness-bench score --bank skill-bench-1
```

7. **Check a pilot day without running it** (prints the plan; no pulls, no model calls). Use the checkout that holds
   the pilot scripts (`priced-in-launch74`, or the pilot checkout after the merge):
```powershell
powershell -ExecutionPolicy Bypass -File E:\priced-in-pc\priced-in-launch74\scripts\method\pilot_day.ps1 -PlanFile E:\priced-in-pc\pilot74-day-plan.DRAFT.json -DryRun
```

8. **Score the M5 smoke questions at t+7** (due Sat 19 Dec 19:35 AEDT or later; the scheduled task does this if you
   registered it):
```powershell
powershell -ExecutionPolicy Bypass -File E:\priced-in-pc\priced-in-launch74\scripts\method\t7_score.ps1 -M5Smoke
```

9. **Run the tests** (about 10 minutes; the last line should say `0 failed`):
```powershell
$env:HF_HOME = "E:\priced-in-pc\hf-cache"; $env:HF_HUB_OFFLINE = "1"; & $py -m pytest -q
```

What not to run yourself: anything with `-Look` (it opens the pilot's sealed questions, and each look can be taken
only once), and the live pilot (`pilot_day.ps1` without `-DryRun`) before the architecture chat signs off.
