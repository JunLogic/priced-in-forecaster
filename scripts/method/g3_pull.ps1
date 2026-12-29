param([switch]$DryRun)

$ErrorActionPreference = 'Stop'
$repo = 'E:\priced-in-pc\priced-in-g3'
$py = 'E:\priced-in-pc\priced-in\.venv\Scripts\python.exe'
$db = 'E:\priced-in-pc\pm-2027-01.db'
$earliest = [DateTimeOffset]::Parse('2027-01-04T00:00:00Z', [Globalization.CultureInfo]::InvariantCulture)
$stamp = [DateTimeOffset]::UtcNow.ToString('yyyyMMddTHHmmssfffZ')
$logDir = Join-Path 'E:\priced-in-pc' "g3-pull-$stamp"

if ($DryRun) {
    Write-Output "At or after $($earliest.ToString('o')) from $repo"
    Write-Output "Save git diff --stat a19c9ab HEAD, pip freeze and Python version in $logDir"
    Write-Output "Run $py scripts/g3/pull_december.py and hash $db"
    exit 0
}
if ([DateTimeOffset]::UtcNow -lt $earliest) { throw 'D-77 pull clock has not opened' }
if (Test-Path -LiteralPath $db) { throw 'The frozen pull database already exists' }

$env:CUDA_VISIBLE_DEVICES = '-1'
$env:PYTHONPATH = Join-Path $repo 'src'
Push-Location $repo
try {
    $changed = @(git diff --name-only a19c9ab HEAD)
    if ($LASTEXITCODE) { throw 'Unable to compare the freeze ref' }
    $allowed = @('docs/build/G3_PREREG_DRAFT.md', 'eval/TEST_LOG.md')
    if (@($changed | Where-Object { $_ -notin $allowed }).Count) { throw 'The frozen checkout has unexpected changes' }
    New-Item -ItemType Directory -Path $logDir | Out-Null
    git diff --stat a19c9ab HEAD | Set-Content -LiteralPath (Join-Path $logDir 'git-diff-stat.txt') -Encoding UTF8
    if ($LASTEXITCODE) { throw 'git diff --stat failed' }
    & $py -m pip freeze | Set-Content -LiteralPath (Join-Path $logDir 'pip-freeze.txt') -Encoding UTF8
    if ($LASTEXITCODE) { throw 'pip freeze failed' }
    & $py --version | Set-Content -LiteralPath (Join-Path $logDir 'python-version.txt') -Encoding UTF8
    if ($LASTEXITCODE) { throw 'Python version check failed' }
    & $py scripts/g3/pull_december.py
    if ($LASTEXITCODE) { throw 'Frozen G3 pull failed. Preserve the partial database' }
    (Get-FileHash -LiteralPath $db -Algorithm SHA256).Hash |
        Tee-Object -FilePath (Join-Path $logDir 'pm-2027-01.sha256')
} finally { Pop-Location }
