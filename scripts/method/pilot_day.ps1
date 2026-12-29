[CmdletBinding(DefaultParameterSetName = 'Batch')]
param(
    [Parameter(Mandatory, ParameterSetName = 'Batch')][string]$Bank,
    [Parameter(ParameterSetName = 'Batch')][string]$SealedBank,
    [Parameter(Mandatory, ParameterSetName = 'Batch')][string]$AsOfUtc,
    [Parameter(Mandatory, ParameterSetName = 'Batch')][string]$Batch,
    [Parameter(Mandatory, ParameterSetName = 'Batch')][string]$Checkout,
    [Parameter(Mandatory, ParameterSetName = 'Plan')][string]$PlanFile,
    [string]$PlansDir = 'E:\priced-in-pc\pilot_plans',
    [ValidateRange(1, 40)][int]$MaxOpusRuns = 40,
    [ValidateRange(1, 100)][double]$NewsCapGb = 10,
    [switch]$Midweek,
    [switch]$DryRun
)
# One pilot batch (D-90.2 day plan): the bank was pulled at as_of (sample-pilot, live folder) or, with -Midweek, built by
# update-bank (per-arm folders b\ and g0\). This script waits for the GKG lag, refreshes and audits news through the slot
# after as_of, runs B (Opus, comparison arm) and G0 on the EXPLORE bank, then on the SEALED confirm bank (its records go
# to the sealed store; no leak scan or L1 on them before the named look), leak-scans and L1-checks explore, verifies and
# commits the chain head. Every B invocation (explore + confirm, no repair) counts against -MaxOpusRuns (D-89: 40/day).
# -PlanFile auto (D-92.2): today's <PlansDir>\day-YYYYMMDD.json (midweek-YYYYMMDD.json with -Midweek); refused when it is missing,
# not today's or under 2 h old (up to 30 minutes of the lag are waited out, so a 14:00 task can follow a 12:00 pull).
# A real run needs a plan file: its `head` pins the code, and pilot_guard.py refuses any checkout but priced-in-launch74 (D-93.1).
$ErrorActionPreference = 'Stop'
$guard = Join-Path $PSScriptRoot 'pilot_guard.py'
$guardPy = 'E:\priced-in-pc\priced-in\.venv\Scripts\python.exe'
$waitS = 0
if ($PlanFile -eq 'auto') {
    $kind = if ($Midweek) { 'midweek' } else { 'day' }
    $auto = & $guardPy $guard plan --plans $PlansDir --kind $kind | Out-String | ConvertFrom-Json
    if (!$auto.ok) {
        if ($DryRun) { Write-Output "Plan (auto, $kind): a real run now would be refused: $($auto.refused)"; exit 0 }
        throw "Refused: $($auto.refused)"
    }
    $PlanFile = $auto.path
    $waitS = [int]$auto.wait_s
    Write-Output "Plan (auto, $kind): $PlanFile, ready in $waitS s"
}
if ($PlanFile) {
    if ($DryRun -and !(Test-Path -LiteralPath $PlanFile)) {
        Write-Output "Plan: $PlanFile (bank, sealed_bank, as_of_utc, batch, checkout, max_opus_runs, midweek)"
        exit 0
    }
    $plan = Get-Content -LiteralPath $PlanFile -Raw -Encoding UTF8 | ConvertFrom-Json
    $Bank = $plan.bank
    $SealedBank = $plan.sealed_bank
    $AsOfUtc = $plan.as_of_utc
    $Batch = $plan.batch
    $Checkout = $plan.checkout
    $MaxOpusRuns = [int]$plan.max_opus_runs
    if ($plan.midweek) { $Midweek = [switch]::Present }
}
if (!$Bank -or !$AsOfUtc -or !$Checkout -or $Batch -notmatch '^[A-Za-z0-9][A-Za-z0-9_-]*$' -or
    $MaxOpusRuns -lt 1 -or $MaxOpusRuns -gt 40) { throw 'Invalid pilot batch plan' }
if ($Midweek -and $Batch -notmatch '-midweek$') { $Batch += '-midweek' }
$py = 'E:\priced-in-pc\priced-in\.venv\Scripts\python.exe'
$when = [DateTimeOffset]::Parse($AsOfUtc, [Globalization.CultureInfo]::InvariantCulture).ToUniversalTime()
$asOf = $when.ToString('yyyy-MM-ddTHH:mm:ssZ')
$slot = 900
$end = [DateTimeOffset]::FromUnixTimeSeconds([long]([Math]::Ceiling($when.ToUnixTimeSeconds() / $slot) * $slot))
$until = $end.ToString('yyyy-MM-ddTHH:mm:ssZ')
$root = Join-Path $Checkout 'runs/method/live-pilot'
$chain = Join-Path $root 'chain/records.jsonl'
$check = Join-Path $PSScriptRoot 'pilot_explore_check.py'
$stamp = [DateTimeOffset]::UtcNow.ToString('yyyyMMddTHHmmssfffZ')
$out = Join-Path $root "$Batch-l1-$stamp.json"
# per-arm banks: an update bank holds b\ and g0\ (each arm sees only its own earlier record)
function Get-ArmBank([string]$base, [string]$arm) { if ($Midweek) { Join-Path $base $arm } else { $base } }

if ($DryRun) {
    Write-Output "Bank: $Bank (explore forecast tasks at $asOf$(if ($Midweek) { '; mid-week update: b\ and g0\' }))"
    Write-Output "Sealed confirm bank: $(if ($SealedBank) { $SealedBank } else { 'none' })"
    Write-Output "Wait for the GKG lag; refresh and audit news through $until before running both comparison arms"
    Write-Output "Run B comparison (Opus high, 30 turns, 600 s) and G0 on explore, then on confirm (sealed); B total <= $MaxOpusRuns"
    Write-Output "Leak-scan both explore arms, check paired L1 and verify $chain"
    Write-Output "Commit the verified chain head for $Batch in $Checkout"
    exit 0
}
if (!$plan -or !$plan.head) { throw 'Refused: a real run needs a plan file with the pinned commit (pilot_asof.ps1 writes it)' }
function Assert-PinnedCode {
    $ok = & $guardPy $guard check --checkout $Checkout --pinned $plan.head | Out-String | ConvertFrom-Json
    if (!$ok.ok) { throw "Refused: $($ok.refused)" }
}
Assert-PinnedCode
if ($waitS) { Start-Sleep -Seconds ($waitS + 5); Assert-PinnedCode }  # the code may have changed during the wait (RR6-S2)
if ($end -gt [DateTimeOffset]::UtcNow.AddHours(-2)) { throw "Wait for the GKG publication lag through $until" }
if ($when -lt [DateTimeOffset]::UtcNow.AddHours(-12)) { throw 'The forecast bank is older than the 12-hour age limit' }

$env:CUDA_VISIBLE_DEVICES = '-1'
$env:PYTHONPATH = Join-Path $Checkout 'src'
Push-Location $Checkout
try {
    $branch = git symbolic-ref --short HEAD
    if ($LASTEXITCODE -or $branch -eq 'main') { throw 'Use a pilot run branch for the chain witness' }
    git diff --cached --quiet
    if ($LASTEXITCODE) { throw 'The pilot checkout has staged changes' }
    $count = @{}
    foreach ($arm in 'b', 'g0') {
        $n = & $py $check preflight (Get-ArmBank $Bank $arm) $asOf
        if ($LASTEXITCODE) { throw "Explore bank preflight failed ($arm)" }
        $count["e-$arm"] = [int]$n
        if ($SealedBank) {
            $n = & $py $check preflight-sealed (Get-ArmBank $SealedBank $arm) $asOf
            if ($LASTEXITCODE) { throw "Sealed bank preflight failed ($arm)" }
            $count["c-$arm"] = [int]$n
        } else { $count["c-$arm"] = 0 }
    }
    $ollama = 'http://127.0.0.1:11434'
    if ($count['e-g0'] + $count['c-g0']) {  # before any Opus run: B without its G0 pair is of little use
        & $py -m implied.method ollama-check --base-url $ollama --model qwen3:8b
        if ($LASTEXITCODE) { throw 'ollama is not ready, nothing was run: start ollama, then start this task again (same day, up to 12 h after the pull)' }
    }
    $opus = $count['e-b'] + $count['c-b']
    if ($opus -gt $MaxOpusRuns) { throw "B needs $opus runs but the plan allows $MaxOpusRuns (D-89 daily cap)" }
    # re-review B-S3: the 40-run cap is per DAY (Melbourne date), shared by every plan of that day (as-of, update, B-live)
    New-Item -ItemType Directory -Force -Path $root | Out-Null
    $ledgerPath = Join-Path $root 'opus_ledger.json'
    $tz = [TimeZoneInfo]::FindSystemTimeZoneById('AUS Eastern Standard Time')
    $today = [TimeZoneInfo]::ConvertTime([DateTimeOffset]::UtcNow, $tz).ToString('yyyy-MM-dd')
    # Another batch may start or end while this one runs, so every change reads the file again under a lock (review of PR #51, B-M1).
    function Update-Ledger([scriptblock]$RunsFor) {
        $lock = $null
        foreach ($try in 1..120) {
            try { $lock = [IO.File]::Open("$ledgerPath.lock", 'OpenOrCreate', 'ReadWrite', 'None'); break } catch [IO.IOException] { Start-Sleep -Milliseconds 500 }
        }
        if (!$lock) { throw "The Opus ledger is locked by another batch: $ledgerPath.lock" }
        try {
            $ledger = @{}
            if (Test-Path -LiteralPath $ledgerPath) {
                $text = Get-Content -LiteralPath $ledgerPath -Raw -Encoding UTF8
                if ([string]::IsNullOrWhiteSpace($text)) { throw "The Opus ledger is empty (a crash while writing?): $ledgerPath" }
                ($text | ConvertFrom-Json).PSObject.Properties |
                    ForEach-Object { $ledger[$_.Name] = @($_.Value) }
            }
            $others = @($ledger[$today] | Where-Object { $_ -and $_.batch -ne $Batch })
            $used = [int]($others | Measure-Object -Property b_runs -Sum).Sum
            $runs = [int](& $RunsFor $used)
            $ledger[$today] = @($others) + @([pscustomobject]@{ batch = $Batch; b_runs = $runs; at = [DateTimeOffset]::UtcNow.ToString('o') })
            $ledger | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath "$ledgerPath.tmp" -Encoding UTF8
            Move-Item -LiteralPath "$ledgerPath.tmp" -Destination $ledgerPath -Force      # never half a file
            $runs
        } finally { $lock.Dispose() }
    }
    # up to 2 runs per stream in reserve, inside the caps, for one repeat after a machine fault (RR6-S1)
    $nStreams = [int]($count['e-b'] -gt 0) + [int]($count['c-b'] -gt 0)
    $reserved = Update-Ledger {
        param($used)
        if ($used + $opus -gt 40) { throw "Daily Opus cap: $used runs already planned on $today; this batch needs $opus (D-89: 40/day)" }
        $free = [Math]::Min($MaxOpusRuns, 40 - $used) - $opus
        $opus + $nStreams * $(if ($nStreams) { [Math]::Min(2, [Math]::Floor($free / $nStreams)) } else { 0 })
    }
    $spare = if ($nStreams) { ($reserved - $opus) / $nStreams } else { 0 }
    # the refresh prints one JSON object on standard output and its log on standard error (RR6-M1)
    $refresh = (& $py -m implied.news refresh --until $until --cap-gb $NewsCapGb | Out-String | ConvertFrom-Json)
    if ($refresh.status -eq 'cap') { throw "The news folder reached its $NewsCapGb GB cap: raise -NewsCapGb (the data is on E:)" }
    if ($LASTEXITCODE -or !$refresh.snapshot.leak_check.HARD_PASS) { throw 'News refresh or its audit failed' }
    $snapshot = $refresh.snapshot
    if ([DateTimeOffset]::Parse($snapshot.covered_until) -lt $when) { throw 'The snapshot does not reach the bank as_of' }
    $common = @('--root', $root, '--no-repair', '--arm', 'comparison', '--news-snapshot', $snapshot.snapshot_id, '--resume')
    $streams = @(@{ tag = ''; base = $Bank; key = 'e' })
    if ($SealedBank) { $streams += @{ tag = '-c'; base = $SealedBank; key = 'c' } }
    foreach ($s in $streams) {
        $nb = $count["$($s.key)-b"]; $ng = $count["$($s.key)-g0"]
        if ($nb) {
            & $py -m implied.method run --tasks (Get-ArmBank $s.base 'b') --batch "$Batch$($s.tag)-b" --limit $nb --max-runs ($nb + $spare) `
                --model claude-opus-5-5 --effort high --max-turns 30 --timeout 600 @common
            if ($LASTEXITCODE) { throw "B comparison batch failed ($($s.key))" }
        }
        if ($ng) {
            & $py -m implied.method run-local --tasks (Get-ArmBank $s.base 'g0') --batch "$Batch$($s.tag)-g0" --limit $ng `
                --max-runs ($ng + 2) --model qwen3:8b --api ollama --base-url $ollama @common
            if ($LASTEXITCODE) { throw "G0 comparison batch failed ($($s.key))" }
        }
    }
    # B is finished: give the unused reserve back to the day (RR7-N6)
    $ran = 0
    if ($count['e-b']) { $ran += [int](& $py $check runs (Join-Path $root "$Batch-b")); if ($LASTEXITCODE) { throw 'No run count (e)' } }
    if ($count['c-b']) { $ran += [int](& $py $check runs-sealed "$Batch-c-b"); if ($LASTEXITCODE) { throw 'No run count (c)' } }
    Update-Ledger { $ran } | Out-Null
    $flags = $false
    foreach ($arm in 'b','g0') {
        $dir = Join-Path $root "$Batch-$arm"
        & $py -m implied.method leak-scan $dir --targets (Get-ArmBank $Bank $arm) --out (Join-Path $dir "leaks-$stamp.json")
        if ($LASTEXITCODE -gt 1) { throw "Leak scan failed for $arm" }
        $flags = $flags -or $LASTEXITCODE -eq 1
    }
    & $py $check l1 (Get-ArmBank $Bank 'b') (Join-Path $root "$Batch-b") (Join-Path $root "$Batch-g0") $out
    if ($LASTEXITCODE) { throw 'Paired L1 check did not produce a report' }
    & $py -m implied.method chain verify $chain
    if ($LASTEXITCODE) { throw 'Forecast chain verification failed' }
    $head = & $py -m implied.method chain head $chain | Out-String | ConvertFrom-Json
    if ($LASTEXITCODE -or !$head.ok) { throw 'No verified forecast chain head' }
    $dir = 'eval/method_v1/chain_heads'
    New-Item -ItemType Directory -Path $dir -Force | Out-Null
    $witness = "$dir/$Batch-$($head.seq).json"
    if (!(Test-Path -LiteralPath $witness)) {
        @{ batch = $Batch; seq = $head.seq; sha256 = $head.head } | ConvertTo-Json | Set-Content -LiteralPath $witness -Encoding UTF8
    }
    git add -- $witness
    if ($LASTEXITCODE) { throw 'Could not stage the chain witness' }
    git diff --cached --quiet -- $witness
    if ($LASTEXITCODE -eq 1) {
        git commit -m "Record pilot chain head for $Batch" -- $witness
        if ($LASTEXITCODE) { throw 'Could not commit the chain witness' }
    } elseif ($LASTEXITCODE -ne 0) { throw 'Could not compare the chain witness' }
    if ($flags) { Write-Error 'A pilot leak scan flagged a record. Pause this batch before scoring.' }
} finally { Pop-Location }
