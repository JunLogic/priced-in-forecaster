[CmdletBinding(DefaultParameterSetName = 'Batch')]
param(
    [Parameter(Mandatory, ParameterSetName = 'Batch')][string]$Bank,
    [Parameter(Mandatory, ParameterSetName = 'Batch')][string]$Batch,
    [Parameter(Mandatory, ParameterSetName = 'Batch')][string]$Due,
    [Parameter(Mandatory, ParameterSetName = 'Batch')][string]$Output,
    [Parameter(Mandatory, ParameterSetName = 'Smoke')][switch]$M5Smoke,
    [string]$LeakReport,
    [string]$Checkout,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$py = 'E:\priced-in-pc\priced-in\.venv\Scripts\python.exe'
$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
if (!$Checkout) { $Checkout = $repo }
if ($M5Smoke) {
    $Bank = 'E:\priced-in-pc\priced-in-m3\runs\method\bank\20261212T082147Z'
    $Batch = 'E:\priced-in-pc\priced-in-m3\runs\method\m5-frontier'
    $Due = '2026-12-19T19:35:00+11:00'
    $Output = Join-Path $repo 'runs/method/m5-t7'
    $LeakReport = 'E:\priced-in-pc\priced-in-m5\eval\method_smoke\leaks_frontier.json'
    $Checkout = 'E:\priced-in-pc\priced-in-plumb'
}
$records = Join-Path $Batch 'records.jsonl'
$leaks = if ($LeakReport) { $LeakReport } else { Join-Path $Batch 'leaks.json' }
$chain = Join-Path $Output 'resolutions.jsonl'
$score = Join-Path $Output 'forecast.json'
$summary = Join-Path $Output 'forecast.md'
$dueTime = [DateTimeOffset]::ParseExact($Due, 'yyyy-MM-ddTHH:mm:sszzz', [Globalization.CultureInfo]::InvariantCulture)

if ($DryRun) {
    Write-Output "Checkout: $Checkout"
    Write-Output "Earliest resolution: $($dueTime.ToString('o'))"
    Write-Output "Resolve forecast tickers from $records against $Bank into $chain"
    Write-Output "Verify $chain and score L2 into $score and $summary"
    exit 0
}
if ([DateTimeOffset]::UtcNow -lt $dueTime) { throw 'The scoring window has not opened' }
if ((Test-Path -LiteralPath $score) -or (Test-Path -LiteralPath $summary)) { throw 'Choose a new output folder for a second report' }

$env:CUDA_VISIBLE_DEVICES = '-1'
$env:PYTHONPATH = Join-Path $Checkout 'src'
Push-Location $Checkout
try {
    $tickers = @(Get-Content -LiteralPath $records -Encoding UTF8 | ForEach-Object {
        $row = $_ | ConvertFrom-Json
        if ($row.mode -eq 'forecast') { $row.question.market_ticker }
    } | Sort-Object -Unique)
    if (!$tickers.Count) { throw 'The supplied batch has no forecast tickers' }
    New-Item -ItemType Directory -Force -Path $Output | Out-Null
    & $py -m implied.method resolve --targets $Bank --records $records --chain $chain --only @tickers
    if ($LASTEXITCODE) { throw 'Resolution failed' }
    & $py -m implied.method chain verify $chain
    if ($LASTEXITCODE) { throw 'Resolution chain verification failed' }
    & $py -m implied.method score --mode forecast --records $records --targets $Bank --leaks $leaks --resolutions $chain --batches $Batch --out $score --md $summary
    if ($LASTEXITCODE) { throw 'L2 scoring failed' }
} finally { Pop-Location }
