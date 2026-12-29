[CmdletBinding()]
param(
    [Parameter(Mandatory)][string[]]$SnapshotId,
    [string[]]$Scored = @(),      # t7_score.ps1 output folders (forecast.json and resolutions.jsonl)
    [string]$NotScored,           # the reason when a day is never scored, e.g. 'void day, D-95'
    [string]$Checkout = 'E:\priced-in-pc\priced-in-launch74',
    [string]$NewsRoot = 'E:\priced-in-pc\ccnews',
    [string]$OriginalsDir = 'E:\priced-in-pc\_snapshot_originals',
    [switch]$Restore,
    [switch]$DryRun
)
# D-94.4: a day snapshot whose day-7 scoring is done becomes <snapshot>\index.sqlite.gz. The order per snapshot: the index still has
# its registered SHA-256; write the copy; the copy unpacks to the same SHA-256; only then MOVE the original to -OriginalsDir.
# Nothing is ever deleted, so the disk gets free space only when Arjun moves -OriginalsDir to another drive himself.
# -Restore unpacks the copy back to index.sqlite (and checks it). -DryRun changes nothing and estimates the saving from 64 samples.
# The frozen index and the newest snapshot are always refused. Run it on a day without a pilot step: it reads the disk for minutes.
$ErrorActionPreference = 'Stop'
$log = Join-Path $OriginalsDir 'moves.log'

function Get-StreamSha([IO.Stream]$s) {
    $h = [Security.Cryptography.SHA256]::Create()
    try { ([BitConverter]::ToString($h.ComputeHash($s)) -replace '-', '').ToLowerInvariant() } finally { $h.Dispose() }
}
function Open-Read([string]$p) { New-Object IO.FileStream($p, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::Read, 4194304) }
function Open-New([string]$p) { New-Object IO.FileStream($p, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None, 4194304) }
function Get-FileSha([string]$p) { $f = Open-Read $p; try { Get-StreamSha $f } finally { $f.Dispose() } }
function Get-GzSha([string]$p) {
    $f = Open-Read $p; $z = New-Object IO.Compression.GZipStream($f, [IO.Compression.CompressionMode]::Decompress)
    try { Get-StreamSha $z } finally { $z.Dispose(); $f.Dispose() }
}
function Write-Gz([string]$from, [string]$to) {
    $in = Open-Read $from; $out = Open-New $to
    $z = New-Object IO.Compression.GZipStream($out, [IO.Compression.CompressionLevel]::Optimal)
    try { $in.CopyTo($z, 4194304) } finally { $z.Dispose(); $out.Dispose(); $in.Dispose() }
}
function Get-SampleRatio([string]$p) {
    $f = Open-Read $p; $buf = New-Object byte[] 1048576; $raw = 0L; $small = 0L
    try {
        for ($i = 0; $i -lt 64; $i++) {
            $f.Position = [long]([Math]::Max(0L, $f.Length - $buf.Length) * ($i / 63.0)); $n = $f.Read($buf, 0, $buf.Length)
            $m = New-Object IO.MemoryStream; $z = New-Object IO.Compression.GZipStream($m, [IO.Compression.CompressionLevel]::Optimal, $true)
            $z.Write($buf, 0, $n); $z.Dispose(); $raw += $n; $small += $m.Length
        }
    } finally { $f.Dispose() }
    $small / $raw
}
function Add-Log([string]$line) {
    New-Item -ItemType Directory -Force -Path $OriginalsDir | Out-Null
    Add-Content -LiteralPath $log -Encoding UTF8 -Value "$([DateTime]::UtcNow.ToString('yyyy-MM-ddTHH:mm:ssZ')) $line"
}
# The question banks (id = their as_of) that ran on a snapshot. Explore batches only: the sealed store is never opened.
function Get-BanksOf([string]$sid) {
    $live = Join-Path $Checkout 'runs\method\live-pilot'
    if (!(Test-Path -LiteralPath $live)) { throw "No pilot runs under $live" }
    foreach ($b in Get-ChildItem -LiteralPath $live -Recurse -Filter batch.json) {
        $cfg = (Get-Content -LiteralPath $b.FullName -Raw -Encoding UTF8 | ConvertFrom-Json).config
        if ($cfg.news_snapshot.id -ne $sid) { continue }
        foreach ($d in Get-ChildItem -LiteralPath $b.DirectoryName -Directory) { if ($d.Name -match '_(\d{8}T\d{6}Z)$') { $Matches[1] } }
    }
}

$snaps = Join-Path $NewsRoot 'snapshots'
$newest = Get-ChildItem -LiteralPath $snaps -Directory -Filter 'refresh-*' | Sort-Object Name | Select-Object -Last 1
$resolved = @(foreach ($s in $Scored) {
    foreach ($f in 'forecast.json', 'resolutions.jsonl') { if (!(Test-Path -LiteralPath (Join-Path $s $f))) { throw "$s is not a finished day-7 scoring: no $f" } }
    Get-Content -LiteralPath (Join-Path $s 'resolutions.jsonl') -Encoding UTF8 | ForEach-Object {
        $p = ($_ | ConvertFrom-Json).payload
        if ($p.kind -eq 'price_t_plus_7') { ($p.task_id -split ':')[-1] } }
} )
foreach ($sid in $SnapshotId) {
    if ($sid -notmatch '^refresh-\d{8}T\d{4}Z$') { throw "$sid is not a day snapshot (the frozen index is never touched)" }
    $dir = Join-Path $snaps $sid; $ix = Join-Path $dir 'index.sqlite'; $gz = "$ix.gz"; $keep = Join-Path $OriginalsDir "$sid.index.sqlite"
    $meta = Get-Content -LiteralPath (Join-Path $dir 'snapshot.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    $sha = $meta.index_sha256.ToLowerInvariant()
    if ($Restore) {
        if (Test-Path -LiteralPath $ix) { throw "$ix is already there" }
        if ($DryRun) { Write-Output "$sid would be unpacked from $gz"; continue }
        $f = Open-Read $gz; $z = New-Object IO.Compression.GZipStream($f, [IO.Compression.CompressionMode]::Decompress); $out = Open-New "$ix.unpacking"
        try { $z.CopyTo($out, 4194304) } finally { $out.Dispose(); $z.Dispose(); $f.Dispose() }
        if ((Get-FileSha "$ix.unpacking") -ne $sha) { throw "$ix.unpacking does not have the registered SHA-256; it was left there, unused" }
        [IO.File]::Move("$ix.unpacking", $ix)
        Add-Log "$sid unpacked to $ix sha256 $sha"
        Write-Output "$sid restored, SHA-256 checked"; continue
    }
    if ($sid -eq $newest.Name) { throw "$sid is the newest snapshot: it may still be in use" }
    if ($NotScored) { $why = "not scored: $NotScored" } else {
        $due = [DateTimeOffset]::Parse($meta.covered_until, [Globalization.CultureInfo]::InvariantCulture).AddDays(7)
        if ([DateTimeOffset]::UtcNow -lt $due) { throw "${sid}: day 7 is only reached at $($due.ToString('u'))" }
        $banks = @(Get-BanksOf $sid | Sort-Object -Unique)
        if (!$banks.Count) { throw "${sid}: no pilot batch used it, so nothing shows that it is scored; give the reason with -NotScored" }
        $open = @($banks | Where-Object { $resolved -notcontains $_ })
        if ($open.Count) { throw "${sid}: no day-7 result given for bank $($open -join ', ') (-Scored)" }
        $why = "scored: $($banks -join ', ')"
    }
    if (!(Test-Path -LiteralPath $ix)) { Write-Output "$sid is already done (no index.sqlite)"; continue }
    $size = (Get-Item -LiteralPath $ix).Length
    if ($DryRun) {
        $r = Get-SampleRatio $ix
        Write-Output ('{0} | {1} | {2:N2} GB -> about {3:N2} GB, saving about {4:N2} GB ({5:P0}) once the original has left this drive' -f $sid, $why, ($size / 1GB), ($size * $r / 1GB), ($size * (1 - $r) / 1GB), (1 - $r))
        continue
    }
    if ([IO.Path]::GetPathRoot($ix) -ne [IO.Path]::GetPathRoot($OriginalsDir)) { throw '-OriginalsDir must be on the same drive: a move to another drive deletes the file here' }
    if ((New-Object IO.DriveInfo([IO.Path]::GetPathRoot($ix))).AvailableFreeSpace -lt $size + 10GB) { throw 'Not enough free space for the copy' }
    foreach ($p in "$gz.part", $keep) { if (Test-Path -LiteralPath $p) { throw "$p exists (an interrupted run?): move it away first" } }
    foreach ($x in '-wal', '-journal') { if ((Test-Path -LiteralPath "$ix$x") -and (Get-Item -LiteralPath "$ix$x").Length) { throw "$ix$x exists: the index is in use" } }
    Write-Output "${sid}: checking the index ($why)"
    if ((Get-FileSha $ix) -ne $sha) { throw "$ix does not have its registered SHA-256; nothing was changed" }
    if (!(Test-Path -LiteralPath $gz)) {
        Write-Output "${sid}: writing the compressed copy"
        Write-Gz $ix "$gz.part"
        if ((Get-GzSha "$gz.part") -ne $sha) { throw "$gz.part does not unpack to the same SHA-256; the original stays" }
        [IO.File]::Move("$gz.part", $gz)
    } elseif ((Get-GzSha $gz) -ne $sha) { throw "$gz does not unpack to the same SHA-256; the original stays" }
    New-Item -ItemType Directory -Force -Path $OriginalsDir | Out-Null
    [IO.File]::Move($ix, $keep)
    Add-Log "$sid moved $ix -> $keep sha256 $sha ($why)"
    Write-Output ('{0}: done, {1:N2} GB -> {2:N2} GB; the original is {3}' -f $sid, ($size / 1GB), ((Get-Item -LiteralPath $gz).Length / 1GB), $keep)
}
