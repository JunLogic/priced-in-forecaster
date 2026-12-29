# Runs the second comparison to its end (docs/method/REPEAT_PLAN.md). One start of the program covers about 18 of the 42 questions, then the
# five-hour allowance is used up and it stops. This loop waits and goes on. It never repeats after technical faults: a person looks first.
#   powershell -ExecutionPolicy Bypass -File E:\priced-in-pc\priced-in-compare2\scripts\method\compare_loop.ps1 -WeekIsFree
param([switch]$WeekIsFree, [string]$Program = '', [string]$Stop = '', [int]$WaitSeconds = 1800)
$root = Split-Path (Split-Path $PSScriptRoot)
if (-not $Stop) { $Stop = Join-Path $root 'runs\harness\bench\compare-repeat-20261226\last_stop.json' }
$last = [datetime]'2026-12-27 10:00'   # no new start after this; the program itself asks no question from then on
if (-not $WeekIsFree) { Write-Output 'Not started. It needs about 20 points of the weekly allowance, and the live run of 28 December comes first. Add -WeekIsFree if the week was at 55% or less at the freeze.'; exit 2 }
if ((Get-Date) -ge $last) { Write-Output 'Not started: too late, see the last day in the plan. Score with --stop-here.'; exit 2 }
$env:PYTHONPATH = Join-Path $root 'src'; $env:PYTHONUTF8 = '1'
do {
  $began = Get-Date
  if ($Program) { & powershell -NoProfile -ExecutionPolicy Bypass -File $Program } else { & 'E:\priced-in-pc\priced-in\.venv\Scripts\python.exe' -m implied.method harness-compare run }
  $code = $LASTEXITCODE; $why = 'no reason was written'
  if ((Test-Path $Stop) -and (Get-Item $Stop).LastWriteTime -ge $began) { $why = (Get-Content $Stop -Raw | ConvertFrom-Json).stopped }
  Write-Output "$(Get-Date -Format 'ddd HH:mm') stopped with code ${code}: $why"
  $again = ($code -eq 3) -and ($why -match 'allowance|usage limit|live|scheduled task') -and ((Get-Date) -lt $last)
  if ($again) { Start-Sleep -Seconds $WaitSeconds }
} while ($again)
exit $code
