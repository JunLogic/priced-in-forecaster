[CmdletBinding()]
param(
    [string]$SignedOff,
    [string]$Checkout = 'E:\priced-in-pc\priced-in-launch74',
    [string]$PlansDir = 'E:\priced-in-pc\pilot_plans',
    [ValidateRange(1, 40)][int]$MaxOpusRuns = 40,
    [int]$Pulls = 8,
    [switch]$Midweek,
    [switch]$DryRun
)
# The 12:00 step of a pilot day (D-92.2). As-of: pull -> <PlansDir>\day-YYYYMMDD.json. -Midweek (3 days after an as-of): update
# banks from day-<today - 3>.json -> <PlansDir>\midweek-YYYYMMDD.json. pilot_day.ps1 / midweek.ps1 -PlanFile auto pick the plan
# up at 14:00. Dates are Melbourne dates. Refused (D-93.1) unless the checkout is priced-in-launch74, holds the sealed store and
# runs the signed-off commit -SignedOff. No model calls here.
$ErrorActionPreference = 'Stop'
$py = 'E:\priced-in-pc\priced-in\.venv\Scripts\python.exe'
$guard = Join-Path $PSScriptRoot 'pilot_guard.py'
$kind = if ($Midweek) { 'midweek' } else { 'day' }
function Invoke-Guard([string[]]$GuardArgs) {
    $r = & $py $guard @GuardArgs | Out-String | ConvertFrom-Json
    if ($LASTEXITCODE -or !$r.ok) { throw "Refused: $($r.refused)" }
    $r
}
$plan = (Invoke-Guard @('path', '--plans', $PlansDir, '--kind', $kind)).path
$extra = @{ Checkout = $Checkout; PlanFile = $plan; MaxOpusRuns = $MaxOpusRuns; Pulls = $Pulls; SignedOff = $SignedOff }
if ($Midweek) {
    $extra['Midweek'] = $true
    $extra['FromPlan'] = (Invoke-Guard @('path', '--plans', $PlansDir, '--kind', 'day', '--days-back', '3')).path
}
if ($DryRun) {
    Write-Output "Guard (NOT checked in a dry run; a real run checks it): $Checkout at the signed-off commit $(if ($SignedOff) { $SignedOff } else { '(-SignedOff, required)' }), with the sealed store"
    & (Join-Path $PSScriptRoot 'pilot_pull.ps1') @extra -DryRun
    exit 0
}
$head = (Invoke-Guard @('check', '--checkout', $Checkout, '--pinned', $SignedOff)).head
if (Test-Path -LiteralPath $plan) { throw "$plan exists; a plan is never overwritten" }
if ($Midweek -and !(Test-Path -LiteralPath $extra['FromPlan'])) { throw "No as-of plan 3 days ago: $($extra['FromPlan'])" }
New-Item -ItemType Directory -Force -Path $PlansDir | Out-Null
Write-Output "Guard passed at $head"
& (Join-Path $PSScriptRoot 'pilot_pull.ps1') @extra
if (!(Test-Path -LiteralPath $plan)) { throw "The pull wrote no plan: $plan" }
