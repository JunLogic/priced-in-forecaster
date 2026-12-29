param([string]$Checkout = 'E:\priced-in-pc\priced-in-live', [string]$Snapshot, [int]$RetrySeconds = 600, [switch]$DryRun)
# The weekly live log (D-80, Tuesday 10:00): snapshot Kalshi, forecast all arms, resolve, push the chain head from the live-log checkout.
# This is the FIXED copy of D-97.2: it runs from its own worktree (priced-in-liveweekly, branch live-weekly-fix), never from launch74.
# Why: snapshot.py prints progress lines before its JSON; the launch74 copy gave all of them to ConvertFrom-Json (22 Dec 2026: no forecast).
# Kalshi only: no Polymarket read before the G3 pull of 4 Jan 2027 (D-85).

$ErrorActionPreference = 'Stop'
$py = 'E:\priced-in-pc\priced-in\.venv\Scripts\python.exe'
$head = 'runs/live/CHAIN_HEAD.txt'
$claudeEarliest = [DateTimeOffset]::Parse('2026-12-15T03:15:00+11:00', [Globalization.CultureInfo]::InvariantCulture)
$start = [DateTimeOffset]::UtcNow.ToString('o')
$tools = 'scripts/live/weekly_tools.py'
$skipped = @('20261221T230004Z')                                 # D-97.1: the week of 22 Dec 2026 is skipped, not made up

# The JSON object in a program's output: it starts at a line with '{' in its first column. Other lines may stand before or after it.
function Read-JsonOutput([string[]]$Lines) {
    for ($i = $Lines.Count - 1; $i -ge 0; $i--) {
        if (!$Lines[$i].StartsWith('{')) { continue }
        for ($j = $Lines.Count - 1; $j -ge $i; $j--) {
            if (!$Lines[$j].TrimEnd().EndsWith('}')) { continue }
            try { return ($Lines[$i..$j] -join "`n") | ConvertFrom-Json } catch { }
        }
    }
}

if ($DryRun) {
    Write-Output "From $Checkout, snapshot Kalshi, forecast all arms with limit 300, then resolve"
    Write-Output "Verify the chain and commit and push $head on the live-log branch"
    exit 0
}
if ($Snapshot -in $skipped) { throw "Refused: the week of snapshot $Snapshot is skipped and not made up (D-97)" }
if ($Snapshot -and $Snapshot -notmatch '^\d{8}T\d{6}Z$') { throw "Not a snapshot id: $Snapshot" }
if ([DateTimeOffset]::UtcNow -lt $claudeEarliest) { throw 'Claude calls are blocked before 15 Dec 03:15 AEDT' }

$env:CUDA_VISIBLE_DEVICES = '-1'
$env:PYTHONPATH = Join-Path $Checkout 'src'
$env:PYTHONIOENCODING = 'utf-8'
$env:GIT_TERMINAL_PROMPT = '0'                                   # unattended: fail, don't wait for a password
if (!$env:GIT_SSH -and !$env:GIT_SSH_COMMAND) { $env:GIT_SSH_COMMAND = 'ssh -o BatchMode=yes' }
Push-Location $Checkout
try {
    $branch = git symbolic-ref --short HEAD
    if ($LASTEXITCODE -or $branch -ne 'live-log') { throw 'Use the live-log checkout' }
    git diff --cached --quiet
    if ($LASTEXITCODE) { throw 'The live-log checkout has staged changes' }
    if (!$Snapshot) {
        $tried = $true
        for ($try = 1; $try -le 3; $try++) {                     # exit 2: nothing collected, nothing written to live.db
            $lines = @(& $py scripts/live/snapshot.py --venues kalshi | ForEach-Object { "$_" })
            $code = $LASTEXITCODE
            $lines | Write-Output
            if ($code -ne 2 -or $try -eq 3) { break }
            Write-Output "No market was collected (try $try of 3). Next try in $RetrySeconds s."
            Start-Sleep -Seconds $RetrySeconds
        }
        if ($code) { throw "Weekly snapshot failed (exit $code)" }
        $made = Read-JsonOutput $lines
        if ("$($made.snapshot_id)" -notmatch '^\d{8}T\d{6}Z$') { throw 'The snapshot program printed no snapshot id: look in live.db before starting again' }
        $Snapshot = $made.snapshot_id
        $pm = $made.venues.polymarket
        if ($pm -and $pm.status -ne 'skipped') { throw "Snapshot $Snapshot read Polymarket ($($pm.status)): not allowed before 4 Jan 2027 (D-85)" }
    }
    Write-Output "Snapshot $Snapshot. Pass -Snapshot $Snapshot to resume this week."
    & $py scripts/live/forecast.py --snapshot $Snapshot --limit 300
    if ($LASTEXITCODE) { throw 'Weekly forecasts failed' }
    $check = @(& $py $tools check --snapshot $Snapshot)
    if ($LASTEXITCODE) { throw 'Weekly chain check failed' }
    $check | Write-Output
    & $py (Join-Path $PSScriptRoot 'resolve_live_kalshi.py')
    $incomplete = $LASTEXITCODE -ne 0 -or @($check | Where-Object { $_ -like 'PROBLEM:*' }).Count -gt 0
    & $py $tools head
    if ($LASTEXITCODE) { throw 'Unable to save the verified chain head' }
    git add -f -- $head
    if ($LASTEXITCODE) { throw 'Unable to stage the chain head' }
    git diff --cached --quiet -- $head
    if ($LASTEXITCODE -eq 1) {
        git commit -m ('Record live chain head ' + (Get-Date -Format yyyy-MM-dd)) -- $head
        if ($LASTEXITCODE) { throw 'Unable to commit the chain head' }
    } elseif ($LASTEXITCODE -ne 0) { throw 'Unable to compare the chain head' }
    git push origin live-log
    if ($LASTEXITCODE) { throw 'Unable to push the chain head' }
    $status = if ($incomplete) { 'incomplete' } else { 'ok' }
    & $py $tools notes --snapshot $Snapshot --start $start --finish ([DateTimeOffset]::UtcNow.ToString('o')) --status $status
    if ($LASTEXITCODE) { throw 'Unable to append the weekly run note' }
    if ($incomplete) { exit 2 }
} catch {
    if ($Snapshot) {
        & $py $tools notes --snapshot $Snapshot --start $start --finish ([DateTimeOffset]::UtcNow.ToString('o')) --status 'failed'
        Write-Output "Inspect the failure and resume using -Snapshot $Snapshot."
    } elseif ($tried) {                                           # D-80: a lost week is recorded too
        & $py $tools notes --start $start --finish ([DateTimeOffset]::UtcNow.ToString('o')) --status 'failed: no snapshot'
    }
    throw
} finally { Pop-Location }
