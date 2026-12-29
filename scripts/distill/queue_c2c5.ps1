<#
 Prompt 43 (qwen_c2c5): GPU queue for the registered Qwen candidates C2, C3, C4, C5 (eval/qwen_test/candidates.json,
 D-73), run one at a time AFTER C1, each = main run + its K = 3 event-fold OOF runs (D-71), same supervisor and resume as
 C1 (scripts/distill/train.py supervise), seeds from candidates.json (seed 0, fold_seed 0). The plan (commands, data,
 readiness) comes from scripts/distill/queue_plan.py.

 It NEVER runs a TUNE prediction, a TUNE truth read, a freeze or an evaluation (queue_plan.check_no_tune refuses one).
 Selection on TUNE is a later, separate step.

 Machine: Arjun's Windows PC. Folder: E:\priced-in-pc\priced-in-c25 (branch qwen-c2c5).
   .\scripts\distill\queue_c2c5.ps1 -DryRun     # plan, waits, gate, estimates; starts nothing, writes nothing
   .\scripts\distill\queue_c2c5.ps1             # real queue (waits for C1, then runs)
 Resume after a crash or reboot: run the same command again. A run with done.json is skipped, an unfinished run resumes
 from its latest checkpoint (supervisor), a candidate with candidate_done.json or not_run.json is skipped.

 Waits (checked every 5 min) before the first GPU step:
   1. C1 main: <C1Main>\done.json
   2. C1 folds: <C1Main>_oof{0,1,2}\done.json and oof_fold{k}.jsonl   (Arjun, 7 Dec 20:55: wait for C1 folds + freeze)
   3. C1 inputs freeze: <C1Freeze> (written by Prompt 31's after_folds.sh after its TUNE predictions), unless -NoWaitFreeze
   4. Prompt 31's TUNE eval json, only if -TuneEvalJson <path> is given
 GPU gate before EVERY run: nvidia-smi lists no compute job AND >= MinFreeGiB free (a compute job = a listed process with
 a numeric memory figure or a model-runner name such as python/ollama; WDDM lists desktop apps with [N/A], ignored).
 Stops: OOM in any run -> status "stopped: oom", exit 4, no config change. Other failure -> "stopped: failed", exit 5.
 C4/C5 (NF4): the queue samples the run's shared GPU memory every 15 s; above 512 MiB (or the run manifest's
 sysmem_fallback) the run is stopped and the candidate is recorded not_run (its registered "when" condition failed);
 C5 then is not_run too. Status: E:\priced-in-pc\qwen_queue_status.json. Log: runs\qwen_c\queue.log.
#>
param(
    [switch]$DryRun,
    [switch]$NoWaitFreeze,
    [string]$TuneEvalJson = "",
    [string[]]$Only = @("C2", "C3", "C4", "C5"),
    [double]$MinFreeGiB = 8.5,
    [string]$Repo = "E:\priced-in-pc\priced-in-c25",
    [string]$C1Main = "E:\priced-in-pc\priced-in-ddata\runs\distill_data\v1_17b_soft_realised",
    [string]$C1Freeze = "E:\priced-in-pc\priced-in-ddata\eval\qwen_train1\c1_tune_inputs_freeze.json",
    [string]$Status = "E:\priced-in-pc\qwen_queue_status.json"
)
$ErrorActionPreference = "Stop"
$Py = "E:\priced-in-pc\priced-in\.venv\Scripts\python.exe"
$SpillBytes = 512MB
Set-Location $Repo
$env:PYTHONPATH = "$Repo\src"
$env:HF_HOME = "E:\priced-in-pc\hf-cache"
$env:HF_HUB_OFFLINE = "1"
$env:PYTHONUTF8 = "1"
$RunsRoot = Join-Path $Repo "runs\qwen_c"
$Log = Join-Path $RunsRoot "queue.log"
$Utf8 = New-Object System.Text.UTF8Encoding $false

function Write-Log([string]$msg) {
    $line = "{0} {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Write-Host $line
    if (-not $DryRun) { [System.IO.File]::AppendAllText($Log, $line + "`n", $Utf8) }
}

$State = [ordered]@{ queue = "qwen_c2c5 (Prompt 43)"; repo = $Repo; state = "starting"; current = $null;
                     updated = $null; candidates = [ordered]@{} }
function Save-Status([string]$NewState) {   # not $state: PowerShell names ignore case, $state would hide $State
    $State.state = $NewState
    $State.updated = (Get-Date).ToString("s")
    if (-not $DryRun) { [System.IO.File]::WriteAllText($Status, ($State | ConvertTo-Json -Depth 8), $Utf8) }
}
function Write-Json([string]$path, $obj) { [System.IO.File]::WriteAllText($path, ($obj | ConvertTo-Json -Depth 8), $Utf8) }

# Under the Windows WDDM driver nvidia-smi lists every desktop app (explorer, browsers, editors) as a compute app with
# used_memory [N/A], and a CUDA job such as C1's python.exe shows [N/A] too. A listed process counts as a compute job
# when its memory is a number or its name is a model runner; the free-memory test is the hard backstop for the rest.
$ComputeNames = "python|ollama|llama|lm ?studio|\blms\b|koboldcpp|vllm|text-generation|comfy|whisper|torch"
function Get-Gate {
    $free = $null; $apps = @(); $listed = 0
    try {
        $free = [double](& nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits) / 1024
        $all = @(& nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | Where-Object { $_.Trim() -ne "" })
        $listed = $all.Count
        $apps = @($all | Where-Object { ($_ -notmatch "\[N/A\]\s*$") -or ($_ -match $ComputeNames) })
    } catch { }
    $ok = ($null -ne $free) -and ($apps.Count -eq 0) -and ($free -ge $MinFreeGiB)
    return [pscustomobject]@{ ok = $ok; free_gib = $free; compute_apps = $apps; listed = $listed }
}
function Format-Gate($g) {
    if ($null -eq $g.free_gib) { return "gate: nvidia-smi gave no answer (no GPU visible)" }
    return ("gate: free {0:N2} GiB (need {1}); compute jobs: {2}{3} (desktop apps listed with [N/A] ignored: {4}) -> {5}" -f `
            $g.free_gib, $MinFreeGiB, $g.compute_apps.Count, $(if ($g.compute_apps.Count) { " [" + ($g.compute_apps -join "; ") + "]" } else { "" }),
            ($g.listed - $g.compute_apps.Count), $(if ($g.ok) { "PASS" } else { "WAIT" }))
}

function Get-WaitState {
    $w = [ordered]@{ "C1 main done" = (Test-Path "$C1Main\done.json") }
    foreach ($k in 0, 1, 2) {
        $w["C1 fold $k done + oof_fold$k"] = (Test-Path "$C1Main`_oof$k\done.json") -and (Test-Path "$C1Main`_oof$k\oof_fold$k.jsonl")
    }
    if (-not $NoWaitFreeze) { $w["C1 inputs freeze"] = (Test-Path $C1Freeze) }
    if ($TuneEvalJson) { $w["Prompt 31 TUNE eval json"] = (Test-Path $TuneEvalJson) }
    return $w
}

function Get-Tree([int]$root) {
    $all = @()
    try { $all = @(Get-CimInstance Win32_Process -ErrorAction Stop | Select-Object ProcessId, ParentProcessId) } catch { }
    $ids = New-Object System.Collections.Generic.List[int]; $ids.Add($root)
    $i = 0
    while ($i -lt $ids.Count) {
        foreach ($p in $all) { if (($p.ParentProcessId -eq $ids[$i]) -and (-not $ids.Contains([int]$p.ProcessId))) { $ids.Add([int]$p.ProcessId) } }
        $i++
    }
    return , $ids   # the comma keeps a one-element list a list (PowerShell unrolls collections on return)
}
function Get-SharedBytes($ids) {
    try { $s = (Get-Counter "\GPU Process Memory(*)\Shared Usage" -ErrorAction Stop).CounterSamples } catch { return $null }
    $sum = 0.0
    foreach ($x in $s) { if ($x.InstanceName -match "^pid_(\d+)_") { if ($ids.Contains([int]$Matches[1])) { $sum += $x.CookedValue } } }
    return $sum
}
function Stop-Tree([int]$root) {   # only processes this queue started: the supervisor first, so it cannot restart
    $ids = Get-Tree $root
    foreach ($id in $ids) { try { Stop-Process -Id $id -Force -ErrorAction Stop } catch { } }
}

# ------------------------------------------------------------------ plan
$PlanText = & $Py -B scripts\distill\queue_plan.py --runs-root $RunsRoot --c1-main $C1Main --only @Only
if ($LASTEXITCODE -ne 0) { Write-Host "STOP: queue_plan.py failed (exit $LASTEXITCODE)"; exit 3 }
$Plan = ($PlanText -join "`n") | ConvertFrom-Json
if (-not $DryRun) { New-Item -ItemType Directory -Force $RunsRoot | Out-Null }
Write-Log ("plan: candidates.json {0}, seed {1}, fold_seed {2}, K {3}, gate >= {4} GiB, spill limit {5} MiB" -f `
    $Plan.candidates_sha256.Substring(0, 12), $Plan.seed, $Plan.fold_seed, $Plan.k, $MinFreeGiB, $Plan.spill_mib)
foreach ($c in $Plan.candidates) {
    $State.candidates[$c.id] = [ordered]@{ status = $(if ($c.ready) { "pending" } else { "not_ready" }); needs = $c.needs;
                                           condition = $c.condition; runs = [ordered]@{}; estimate_min = $c.estimate.minutes }
    $est = $(if ($null -ne $c.estimate.minutes) { "~{0} min ({1:N1} h)" -f $c.estimate.minutes, ($c.estimate.minutes / 60) } else { $c.estimate.why })
    Write-Log ("{0}: {1} {2}{3}{4} ready={5} | estimate {6}" -f $c.id, $c.model, $c.target_mode, $(if ($c.polymarket_train) { " +Polymarket" } else { "" }),
        $(if ($c.quant4) { " NF4" } else { "" }), $c.ready, $est)
    if (-not $c.ready) { foreach ($n in $c.needs) { Write-Log "    needs: $n" } }
    Write-Log ("    condition: {0}" -f $c.condition)
    foreach ($r in $c.runs) { Write-Log ("    {0} ({1} steps): {2} {3}" -f $r.name, $r.steps, $Py, ($r.args -join " ")) }
}

# ------------------------------------------------------------------ waits
$w = Get-WaitState
foreach ($k in $w.Keys) { Write-Log ("wait: {0}: {1}" -f $k, $(if ($w[$k]) { "yes" } else { "not yet" })) }
Write-Log (Format-Gate (Get-Gate))
if ($DryRun) { Write-Host "dry run: nothing started, no status or log written"; exit 0 }

Save-Status "waiting for C1"
$t0 = Get-Date; $lastNote = Get-Date "2000-01-01"
while ($true) {
    $w = Get-WaitState
    $missing = @($w.Keys | Where-Object { -not $w[$_] })
    if ($missing.Count -eq 0) { break }
    if (((Get-Date) - $lastNote).TotalMinutes -ge 30) { Write-Log ("waiting for: " + ($missing -join ", ")); $lastNote = Get-Date }
    Start-Sleep -Seconds 300
}
Write-Log ("C1 waits passed after {0:N0} min" -f ((Get-Date) - $t0).TotalMinutes)

# ------------------------------------------------------------------ runs
function Invoke-Run($c, $r) {
    # returns "done" | "spill" | "oom" | "failed"
    $out = $r.out
    if (Test-Path "$out\done.json") { Write-Log "$($c.id)/$($r.name): already done"; return "done" }
    New-Item -ItemType Directory -Force $out | Out-Null
    $lastNote = Get-Date "2000-01-01"
    while ($true) {
        $g = Get-Gate
        if ($g.ok) { break }
        if (((Get-Date) - $lastNote).TotalMinutes -ge 30) { Write-Log ("$($c.id)/$($r.name) " + (Format-Gate $g)); $lastNote = Get-Date }
        Start-Sleep -Seconds 300
    }
    Write-Log ("$($c.id)/$($r.name) start; " + (Format-Gate $g))
    Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue   # the GPU is wanted here
    $State.current = "$($c.id)/$($r.name)"; $State.candidates[$c.id].runs[$r.name] = "running"; $State.candidates[$c.id].status = "running"
    Save-Status "running"
    $p = Start-Process -FilePath $Py -ArgumentList $r.args -WorkingDirectory $Repo -NoNewWindow -PassThru `
        -RedirectStandardOutput "$out\queue_stdout.log" -RedirectStandardError "$out\queue_stderr.log"
    $null = $p.Handle   # keeps the exit code readable after the process ends
    $peak = 0.0; $spilled = $false
    while (-not $p.HasExited) {
        Start-Sleep -Seconds 15
        if ($c.watch_spill -and -not $p.HasExited) {
            $sh = Get-SharedBytes (Get-Tree $p.Id)
            if ($null -ne $sh) {
                if ($sh -gt $peak) { $peak = $sh }
                if ($sh -gt $SpillBytes) {
                    Write-Log ("$($c.id)/$($r.name): shared GPU memory {0:N0} MiB > 512 MiB: stopping the run (registered condition failed)" -f ($sh / 1MB))
                    Stop-Tree $p.Id; $spilled = $true; break
                }
            }
        }
    }
    if ($spilled) { return "spill" }
    $p.WaitForExit()
    Write-Log ("$($c.id)/$($r.name): supervisor exit {0}; peak shared seen by the queue {1:N0} MiB" -f $p.ExitCode, ($peak / 1MB))
    if (Test-Path "$out\done.json") {
        $man = Get-Content "$out\run_manifest.json" -Raw | ConvertFrom-Json
        if ($c.watch_spill -and $man.process_gpu_memory -and $man.process_gpu_memory.sysmem_fallback) {
            Write-Log "$($c.id)/$($r.name): run manifest reports sysmem_fallback (shared > 512 MiB)"; return "spill"
        }
        return "done"
    }
    $text = ""
    foreach ($f in @(Get-ChildItem $out -Filter "train.attempt*.log" -ErrorAction SilentlyContinue)) { $text += (Get-Content $f.FullName -Raw) }
    if ($text -match "OutOfMemoryError|CUDA out of memory|out of memory") { return "oom" }
    return "failed"
}

foreach ($c in $Plan.candidates) {
    $base = Join-Path $RunsRoot $c.id
    $st = $State.candidates[$c.id]
    if (Test-Path "$base\candidate_done.json") { $st.status = "done"; Write-Log "$($c.id): already done"; continue }
    if (Test-Path "$base\not_run.json") { $st.status = "not_run"; $st.reason = (Get-Content "$base\not_run.json" -Raw | ConvertFrom-Json).reason; Write-Log "$($c.id): not_run (recorded earlier)"; continue }
    $why = $null
    if (-not $c.ready) { $why = "not ready: " + ($c.needs -join "; ") }
    foreach ($dep in $c.after) {
        if (-not $State.candidates.Contains($dep)) {
            if (-not (Test-Path (Join-Path $RunsRoot "$dep\candidate_done.json"))) { $why = "needs $dep finished (not in this queue's -Only list and not done)" }
        } elseif ($State.candidates[$dep].status -ne "done") { $why = "needs ${dep}: its condition did not hold ($($State.candidates[$dep].status))" }
    }
    if ($why) {
        New-Item -ItemType Directory -Force $base | Out-Null
        Write-Json "$base\not_run.json" ([ordered]@{ id = $c.id; reason = $why; time = (Get-Date).ToString("s") })
        $st.status = "not_run"; $st.reason = $why; Write-Log "$($c.id): not_run: $why"; Save-Status "running"; continue
    }
    $hashes = [ordered]@{}
    foreach ($r in $c.runs) {
        $res = Invoke-Run $c $r
        $st.runs[$r.name] = $res
        if ($res -eq "done") { $hashes[$r.name] = Get-Content "$($r.out)\done.json" -Raw | ConvertFrom-Json; Save-Status "running"; continue }
        if ($res -eq "spill") {
            $why = "registered condition failed: shared GPU memory over 512 MiB in $($r.name)"
            Write-Json "$base\not_run.json" ([ordered]@{ id = $c.id; reason = $why; run = $r.name; time = (Get-Date).ToString("s") })
            $st.status = "not_run"; $st.reason = $why; Write-Log "$($c.id): not_run: $why"; Save-Status "running"; break
        }
        $st.status = $res; $State.current = "$($c.id)/$($r.name)"
        Write-Log "$($c.id)/$($r.name): $res -> queue stopped, no config change. Logs: $($r.out)\train.attempt*.log"
        Save-Status "stopped: $res in $($c.id)/$($r.name)"
        if ($res -eq "oom") { exit 4 } else { exit 5 }
    }
    if ($st.status -eq "not_run") { continue }
    Write-Json "$base\candidate_done.json" ([ordered]@{ id = $c.id; model = $c.model; target_mode = $c.target_mode;
        polymarket_train = $c.polymarket_train; quant4 = $c.quant4; data = $c.data; data_sha256 = $c.data_sha256;
        candidates_sha256 = $Plan.candidates_sha256; runs = $hashes; time = (Get-Date).ToString("s") })
    $st.status = "done"; Write-Log "$($c.id): done (main + $($Plan.k) folds)"; Save-Status "running"
}
$State.current = $null
Save-Status "done"
Write-Log "queue finished"
exit 0
