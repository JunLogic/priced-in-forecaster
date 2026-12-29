[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[0-9a-f]{40}$')][string]$SignedOff,
    [string]$Checkout = 'E:\priced-in-pc\priced-in-launch74',
    [string]$LogDir = 'E:\priced-in-pc\pilot_logs',
    [ValidateRange(1, 100)][double]$NewsCapGb = 20,
    [switch]$DryRun
)
# Point the four registered pilot tasks at a newly signed-off commit and at run_hidden.py (no window, normal priority).
# ARJUN runs this, after the architecture chat signs off; no agent runs it without -DryRun. It changes what the existing tasks
# start and their priority (7 -> 5), never their dates, and it neither creates, enables nor starts a task. It first checks the
# checkout with pilot_guard.py, and reads every task back at the end.
$ErrorActionPreference = 'Stop'
$py = 'E:\priced-in-pc\priced-in\.venv\Scripts\python.exe'
$pyw = Join-Path (Split-Path $py) 'pythonw.exe'
$here = Join-Path $Checkout 'scripts\method'
$cap = $NewsCapGb.ToString([Globalization.CultureInfo]::InvariantCulture)
$steps = [ordered]@{
    PricedInPilotPull        = "asof.log pilot_asof.ps1 -SignedOff $SignedOff"
    PricedInPilotDay         = "day.log pilot_day.ps1 -PlanFile auto -NewsCapGb $cap"
    PricedInPilotMidweekPull = "asof.log pilot_asof.ps1 -Midweek -SignedOff $SignedOff"
    PricedInPilotMidweek     = "day.log midweek.ps1 -PlanFile auto -NewsCapGb $cap"
}
$want = [ordered]@{}
foreach ($name in $steps.Keys) { $want[$name] = "`"$here\run_hidden.py`" $LogDir\$($steps[$name])" }
if ($DryRun) {
    foreach ($name in $want.Keys) { Write-Output "$name | $pyw $($want[$name])" }
    exit 0
}
$ok = & $py (Join-Path $here 'pilot_guard.py') check --checkout $Checkout --pinned $SignedOff | Out-String | ConvertFrom-Json
if (!$ok.ok) { throw "Refused, no task was changed: $($ok.refused)" }
foreach ($f in $pyw, "$here\run_hidden.py") { if (!(Test-Path -LiteralPath $f)) { throw "No task was changed: $f is missing" } }
$tasks = @{}
foreach ($name in $want.Keys) { $tasks[$name] = Get-ScheduledTask -TaskName $name }   # all four must exist before one is changed
foreach ($name in $want.Keys) { if ($tasks[$name].State -eq 'Running') { throw "No task was changed: $name is running" } }
foreach ($name in $want.Keys) {
    $set = $tasks[$name].Settings
    $set.Priority = 5
    Set-ScheduledTask -TaskName $name -Action (New-ScheduledTaskAction -Execute $pyw -Argument $want[$name]) -Settings $set | Out-Null
}
$bad = 0
foreach ($name in $want.Keys) {
    $t = Get-ScheduledTask -TaskName $name
    $good = $t.Actions.Count -eq 1 -and $t.Actions[0].Execute -eq $pyw -and $t.Actions[0].Arguments -eq $want[$name] -and $t.Settings.Priority -eq 5
    if (!$good) { $bad++ }
    Write-Output "$(if ($good) { 'OK ' } else { 'BAD' }) $name | $($t.State) | next $((Get-ScheduledTaskInfo -TaskName $name).NextRunTime)"
}
if ($bad) { throw "$bad task(s) are not as intended: do not start the pilot, send this output to the architecture chat" }
