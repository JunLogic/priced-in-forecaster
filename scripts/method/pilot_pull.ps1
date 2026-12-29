[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Checkout,
    [Parameter(Mandatory)][string]$PlanFile,
    [string]$Batch,
    [ValidateRange(1, 40)][int]$MaxOpusRuns = 40,
    [int]$Pulls = 8,
    [string]$FromPlan,
    [string]$SignedOff,
    [switch]$Midweek,
    [switch]$DryRun
)
# Step 1 of a pilot day (D-90.2). As-of: a live read-only Kalshi pull into the LIVE candidate folder (sample-pilot
# --candidates eval/method_v1/pilot/live); explore tasks to runs/method/live-pilot/banks/<pull_id>, confirm tasks to the
# sealed store. The new candidate packet is pinned in config/seal.json and committed with it (a deleted or edited live
# packet then refuses every sealed read). -Midweek: update banks (explore and sealed, per arm) from the as-of plan
# -FromPlan and its batches. Writes -PlanFile for pilot_day.ps1, which runs >= 2 h later (GKG publication lag).
# No model calls here. A pilot day calls this through pilot_asof.ps1, which checks the checkout first (D-93.1).
$ErrorActionPreference = 'Stop'
$py = 'E:\priced-in-pc\priced-in\.venv\Scripts\python.exe'
if ($DryRun) {
    if ($Midweek) {
        Write-Output "Midweek: update banks from $FromPlan (explore b\ g0\, sealed b\ g0\) at now; plan -> $PlanFile"
    } else {
        Write-Output "As-of: sample-pilot --candidates eval/method_v1/pilot/live --pulls $Pulls in $Checkout; pin + commit the packet"
        Write-Output "Plan -> $PlanFile (bank, sealed_bank, as_of_utc, batch, checkout, max_opus_runs $MaxOpusRuns)"
    }
    exit 0
}
if (!$SignedOff) { throw 'Give -SignedOff <commit>: the plan pins only code the guard accepts (D-93.1)' }
if (Test-Path -LiteralPath $PlanFile) { throw "$PlanFile exists; a plan is never overwritten" }  # before the live pull
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:PYTHONPATH = Join-Path $Checkout 'src'
Push-Location $Checkout
try {
    $branch = git symbolic-ref --short HEAD
    if ($LASTEXITCODE -or $branch -eq 'main') { throw 'Use a pilot run branch' }
    git diff --cached --quiet
    if ($LASTEXITCODE) { throw 'The pilot checkout has staged changes' }
    $root = Join-Path $Checkout 'runs/method/live-pilot'
    if ($Midweek) {
        $p0 = Get-Content -LiteralPath $FromPlan -Raw -Encoding UTF8 | ConvertFrom-Json
        $args0 = @('--arm', "b=$(Join-Path $root "$($p0.batch)-b")", '--arm', "g0=$(Join-Path $root "$($p0.batch)-g0")")
        $u = & $py -m implied.method update-bank --bank $p0.bank @args0 --out (Join-Path $root 'updates') | Out-String | ConvertFrom-Json
        if ($LASTEXITCODE -or !$u.ok) { throw 'Explore update bank failed' }
        $sealedBank = $null
        if ($p0.sealed_bank) {
            $sroot = & $py -c "from implied.method import seal; print(seal.sealed_root())"
            $sargs = @('--arm', "b=$(Join-Path $sroot "runs/$($p0.batch)-c-b")", '--arm', "g0=$(Join-Path $sroot "runs/$($p0.batch)-c-g0")")
            $su = & $py -m implied.method update-bank --bank $p0.sealed_bank @sargs --sealed | Out-String | ConvertFrom-Json
            if ($LASTEXITCODE -or !$su.ok) { throw 'Sealed update bank failed' }
            $sealedBank = Join-Path $sroot "banks/$($su.update_id)"
        }
        $plan = [ordered]@{ bank = $u.out; sealed_bank = $sealedBank
            as_of_utc = [DateTimeOffset]::FromUnixTimeSeconds([long]$u.as_of).ToString('yyyy-MM-ddTHH:mm:ssZ')
            batch = "$($p0.batch)-midweek"; checkout = $Checkout; max_opus_runs = $MaxOpusRuns; midweek = $true
            counts = @{ explore = $u.counts; sealed = $(if ($sealedBank) { $su.counts } else { $null }) } }
    } else {
        $pull = & $py -m implied.method sample --pilot --out (Join-Path $root 'banks') --candidates eval/method_v1/pilot/live --pulls $Pulls | Out-String | ConvertFrom-Json
        if ($LASTEXITCODE -or !$pull.ok) { throw 'Live pilot pull failed' }
        $packet = "eval/method_v1/pilot/live/" + (Split-Path $pull.candidate_file -Leaf)
        & $py -c "import json,sys; from implied.method import seal; p=seal.CONFIG_PATH; c=json.loads(p.read_text(encoding='utf-8')); c['pinned_candidates'][sys.argv[1]]=seal._sha_file(seal.REPO_ROOT/sys.argv[1]); p.write_text(json.dumps(c, indent=2)+'\n', encoding='utf-8', newline='\n')" $packet
        if ($LASTEXITCODE) { throw 'Could not pin the live packet' }
        git add -- $packet src/implied/method/config/seal.json
        git commit -m "pilot live pull $($pull.pull_id): candidate packet (no prices) pinned in the seal" -- $packet src/implied/method/config/seal.json
        if ($LASTEXITCODE) { throw 'Could not commit the live packet' }
        $sroot = & $py -c "from implied.method import seal; print(seal.sealed_root())"
        $sealedBank = Join-Path $sroot "banks/$($pull.pull_id)"
        if (!(Test-Path (Join-Path $sealedBank 'tasks/forecast.jsonl')) -or !(Get-Content (Join-Path $sealedBank 'tasks/forecast.jsonl') -TotalCount 1)) { $sealedBank = $null }
        $asOfUtc = [DateTime]::ParseExact($pull.pull_id, 'yyyyMMddTHHmmssZ', [Globalization.CultureInfo]::InvariantCulture,
            [Globalization.DateTimeStyles]::AdjustToUniversal -bor [Globalization.DateTimeStyles]::AssumeUniversal).ToString('yyyy-MM-ddTHH:mm:ssZ')
        $plan = [ordered]@{ bank = (Join-Path $root "banks/$($pull.pull_id)"); sealed_bank = $sealedBank; as_of_utc = $asOfUtc
            batch = $(if ($Batch) { $Batch } else { "pilot-$($pull.pull_id)" }); checkout = $Checkout; max_opus_runs = $MaxOpusRuns
            midweek = $false; counts = $pull.counts; shortfalls = $pull.shortfalls }
    }
    # D-93.1: pilot_day.ps1 runs only this code. The guard looks again after the pull: a commit made meanwhile is not signed off.
    $ok = & $py (Join-Path $PSScriptRoot 'pilot_guard.py') check --checkout $Checkout --pinned $SignedOff | Out-String | ConvertFrom-Json
    if (!$ok.ok) { throw "Refused after the pull: $($ok.refused)" }
    $plan['head'] = $ok.head
    if (Test-Path -LiteralPath $PlanFile) { throw "$PlanFile exists; a plan is never overwritten" }
    $plan | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $PlanFile -Encoding UTF8
    Write-Output ($plan | ConvertTo-Json -Depth 6)
} finally { Pop-Location }
