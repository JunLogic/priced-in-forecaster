[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('Pull', 'Run')][string]$Step,
    [Parameter(Mandatory)][string]$FromPlan,
    [string]$SignedOff,
    [string]$Checkout = 'E:\priced-in-pc\priced-in-launch74',
    [string]$PlansDir = 'E:\priced-in-pc\pilot_plans',
    [ValidateRange(1, 20)][int]$Subset = 20,
    [ValidateRange(1, 100)][double]$NewsCapGb = 10,
    [switch]$DryRun
)
# The daily update loop (WS-4d, D-86): the same seeded 20 EXPLORE questions of one as-of plan, updated once a day. No confirm question.
#   -Step Pull  (12:00)  update-bank --subset from -FromPlan and the arms' latest records -> <PlansDir>\daily-YYYYMMDD.json. No model calls.
#   -Step Run   (14:00)  pilot_day.ps1 on that plan (news refresh, B then G0, leak scan, L1, chain head), then update-log: one
#                        'change' entry per update in the hash chain (evidence added, removed, changed; p0 and q before and after).
# The questions are picked by SHA-256(batch name, task id), so every day has the same ones. Records that the leak scan flagged or never
# saw are not handed on as a prior. B's runs count in the pilot's ledger of 40 a day. The pilot goes first: both
# steps refuse on a day that has an as-of or mid-week plan. Not registered as a task by any script.
# The same guard as the pilot: only priced-in-launch74 at the signed-off commit. Dates are Melbourne dates.
$ErrorActionPreference = 'Stop'
$py = 'E:\priced-in-pc\priced-in\.venv\Scripts\python.exe'
$guard = Join-Path $PSScriptRoot 'pilot_guard.py'
function Invoke-Guard([string[]]$GuardArgs) {
    $r = & $py $guard @GuardArgs | Out-String | ConvertFrom-Json
    if ($LASTEXITCODE -or !$r.ok) { throw "Refused: $($r.refused)" }
    $r
}
$planFile = (Invoke-Guard @('path', '--plans', $PlansDir, '--kind', 'daily')).path
if ($DryRun) {
    Write-Output "Guard (NOT checked in a dry run): $Checkout at the signed-off commit $(if ($SignedOff) { $SignedOff } else { '(-SignedOff, required for Pull)' })"
    if ($Step -eq 'Pull') { Write-Output "Update bank: $Subset explore questions of $FromPlan, arms b and g0, prior = each arm's latest record; plan -> $planFile" }
    else { Write-Output "Run $planFile with pilot_day.ps1 -Midweek, then update-log for b and g0; B runs <= $Subset" }
    exit 0
}
foreach ($kind in 'day', 'midweek') {
    $pilot = (Invoke-Guard @('path', '--plans', $PlansDir, '--kind', $kind)).path
    if (Test-Path -LiteralPath $pilot) { throw "Refused: today is a pilot day ($pilot); the daily loop would use its Opus runs" }
}
$p0 = Get-Content -LiteralPath $FromPlan -Raw -Encoding UTF8 | ConvertFrom-Json
if (!$p0.bank -or !$p0.batch -or $p0.midweek) { throw "$FromPlan is not an as-of plan" }
$root = Join-Path $Checkout 'runs/method/live-pilot'
$chain = Join-Path $root 'chain/records.jsonl'
$pinned = if ($Step -eq 'Pull') { $SignedOff } else { (Get-Content -LiteralPath $planFile -Raw -Encoding UTF8 | ConvertFrom-Json).head }
Invoke-Guard @('check', '--checkout', $Checkout, '--pinned', $pinned) | Out-Null
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:PYTHONPATH = Join-Path $Checkout 'src'
if ($Step -eq 'Pull') {
    if (Test-Path -LiteralPath $planFile) { throw "$planFile exists; a plan is never overwritten" }
    if (!(Test-Path -LiteralPath (Join-Path $root "$($p0.batch)-b/records.jsonl"))) { throw "No finished as-of batch yet: $($p0.batch)-b" }
    $arms = @()
    foreach ($arm in 'b', 'g0') {
        $arms += @('--arm', "$arm=$(Join-Path $root "$($p0.batch)-$arm")")
        # earlier updates of this as-of batch: daily ones and the mid-week one
        Get-ChildItem -LiteralPath $root -Directory -Filter "$($p0.batch)-*midweek-$arm" | Sort-Object Name | ForEach-Object {
            if (Test-Path -LiteralPath (Join-Path $_.FullName 'records.jsonl')) { $arms += @('--arm', "$arm=$($_.FullName)") }
        }
    }
    Push-Location $Checkout
    try {
        $u = & $py -m implied.method update-bank --bank $p0.bank @arms --out (Join-Path $root 'updates') --subset $Subset --seed $p0.batch |
            Out-String | ConvertFrom-Json
        if ($LASTEXITCODE -or !$u.ok) { throw 'Daily update bank failed' }
        if ($u.counts.b.tasks -lt 1) { throw 'No question left to update (closed, or past the original due time)' }
        $head = (Invoke-Guard @('check', '--checkout', $Checkout, '--pinned', $SignedOff)).head     # again: the pull takes minutes
    } finally { Pop-Location }
    New-Item -ItemType Directory -Force -Path $PlansDir | Out-Null
    $at = [DateTimeOffset]::FromUnixTimeSeconds([long]$u.as_of).ToString('yyyy-MM-ddTHH:mm:ssZ')
    $plan = [ordered]@{ bank = $u.out; sealed_bank = $null; as_of_utc = $at; batch = "$($p0.batch)-d$((Split-Path $planFile -Leaf) -replace '\D')-midweek"      # the Melbourne date
        checkout = $Checkout; max_opus_runs = $Subset; midweek = $true; daily = $true; from_plan = $FromPlan; counts = $u.counts; head = $head }
    $plan | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $planFile -Encoding UTF8
    Write-Output ($plan | ConvertTo-Json -Depth 6)
    exit 0
}
$plan = Get-Content -LiteralPath $planFile -Raw -Encoding UTF8 | ConvertFrom-Json
if (!$plan.daily -or $plan.sealed_bank) { throw "$planFile is not a daily plan" }
$wait = [int](Invoke-Guard @('plan', '--plans', $PlansDir, '--kind', 'daily')).wait_s
if ($wait) { Start-Sleep -Seconds ($wait + 5) }                    # pilot_day.ps1 checks the code again
& (Join-Path $PSScriptRoot 'pilot_day.ps1') -PlanFile $planFile -PlansDir $PlansDir -NewsCapGb $NewsCapGb -Midweek
Push-Location $Checkout
try {
    foreach ($arm in 'b', 'g0') {
        & $py -m implied.method update-log --bank (Join-Path $plan.bank $arm) --batch (Join-Path $root "$($plan.batch)-$arm") --chain $chain
        if ($LASTEXITCODE) { throw "update-log failed ($arm)" }
    }
    & $py -m implied.method chain verify $chain
    if ($LASTEXITCODE) { throw 'Forecast chain verification failed' }
    # the day run committed the chain head before these entries: commit the new one too
    $h = & $py -m implied.method chain head $chain | Out-String | ConvertFrom-Json
    if ($LASTEXITCODE -or !$h.ok) { throw 'No verified forecast chain head' }
    $witness = "eval/method_v1/chain_heads/$($plan.batch)-updates-$($h.seq).json"
    if (!(Test-Path -LiteralPath $witness)) {
        @{ batch = $plan.batch; seq = $h.seq; sha256 = $h.head } | ConvertTo-Json | Set-Content -LiteralPath $witness -Encoding UTF8
    }
    git add -- $witness                                           # also when an earlier commit of it failed
    if ($LASTEXITCODE) { throw 'Could not stage the chain witness' }
    git diff --cached --quiet -- $witness
    if ($LASTEXITCODE) {
        git commit -m "Record chain head after the update log of $($plan.batch)" -- $witness
        if ($LASTEXITCODE) { throw 'Could not commit the chain witness' }
    }
} finally { Pop-Location }
