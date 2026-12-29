<#
 Prompt 58 (c2c5_tune_tooling): TUNE predict + freeze, then (separately, after an independent review) the ONE logged
 TUNE look, for one finished candidate C2..C5 (eval/qwen_test/candidates.json, D-73). Code: this worktree (qwen-select,
 based on qwen-train1 f595632, i.e. the bf38b62 guards that cleared rereview3). Inputs (read only): the queue's runs
 <RunsRoot>\<Id>\{main,oof0,oof1,oof2} and the TUNE contexts. Helper: scripts\qwen_test\tune_candidate.py.

 Machine: Arjun's Windows PC. Folder: E:\priced-in-pc\priced-in-sel. PowerShell.

 1) Default (no -Look): predict + freeze, then STOP.
      .\scripts\qwen_test\tune_candidate.ps1 -Id C2 -DryRun   # checks, gate and commands; starts nothing, writes nothing
      .\scripts\qwen_test\tune_candidate.ps1 -Id C2
    a. CPU precheck: the queue finished all four runs (done.json), the run is the registered candidate (model, target
       mode, NF4, caps, data hash), data and adapter hashes match the manifest, OOF provenance (K = 3, fold_seed 0,
       same config and data, each file exactly its held-out fold), and the candidate's TUNE rows equal C1's
       (select_final needs that; a mismatch must show before a look is spent).
    b. GPU gate, as the queue's (no compute job, >= MinFreeGiB free; desktop apps listed with [N/A] ignored), checked
       twice 120 s apart so a queue run that starts in between is seen. Then train.py predict-tune: the config and the
       readout come from the run's own manifest (C2: greedy answer text, fallback b; soft: value head). Resume: an
       existing prediction with its manifest (same adapter) is kept.
    c. CPU: train.py freeze-tune (format 2: predictions, OOF, data, contexts, D-74 set), then git commit of the freeze
       ONLY. No truth is read. Push it (the script prints the command).
 2) -Look -Cleared <sha>: ONLY after an independent review cleared <sha>. <sha> is the full 40-character commit SHA;
    a committed docs\reviews\*.md (on origin/main or this branch) must name it under "Verdict: CLEAR", and no code may
    have changed since. The freeze must be pushed: HEAD must equal origin/<branch> (checked after a git fetch).
      .\scripts\qwen_test\tune_candidate.ps1 -Id C2 -Look -Cleared <sha> -DryRun
      .\scripts\qwen_test\tune_candidate.ps1 -Id C2 -Look -Cleared <sha>
    tune-truth (kalshi.db hashed before/after) -> commit truth record + looks log -> push -> evaluate -> commit report
    + log -> push. If a step fails, the looks log is committed and pushed anyway, so a spent look stays on origin.
    One look per candidate, by the hashes of its adapter, freeze, predictions and OOF files, not by file names:
    refuses if the looks log holds an evaluate of this candidate or a truth read that did not finish. Resumes at
    evaluate if the truth was read, recorded, committed and pushed. train.py makes the same checks itself.
 3) -RecordNotRun: the queue wrote <RunsRoot>\<Id>\not_run.json (e.g. C4 spill): copy it to
    eval\qwen_select\<Id>_not_run.json and commit it (select_final.ps1 needs it).
 Exit: 0 OK, 2 refused, 3 a step failed.
#>
param(
    [Parameter(Mandatory = $true)][ValidateSet("C2", "C3", "C4", "C5")][string]$Id,
    [switch]$Look,
    [string]$Cleared = "",
    [switch]$RecordNotRun,
    [switch]$DryRun,
    [double]$MinFreeGiB = 8.5,
    [string]$Repo = "E:\priced-in-pc\priced-in-sel",
    [string]$RunsRoot = "E:\priced-in-pc\priced-in-c25\runs\qwen_c",
    [string]$Contexts = "E:\priced-in-pc\priced-in-ddata\runs\distill_data\contexts_tune.json",
    [string]$C1Root = "E:\priced-in-pc\priced-in-ddata"
)
$ErrorActionPreference = "Stop"
$Py = "E:\priced-in-pc\priced-in\.venv\Scripts\python.exe"
Set-Location $Repo
$env:PYTHONPATH = "$Repo\src"
$env:HF_HOME = "E:\priced-in-pc\hf-cache"
$env:HF_HUB_OFFLINE = "1"
$env:PYTHONUTF8 = "1"
$Common = @("--id", $Id, "--runs-root", $RunsRoot, "--contexts", $Contexts, "--c1-root", $C1Root)

function Use-Cpu { $env:CUDA_VISIBLE_DEVICES = "-1" }   # NOT empty: an empty value does not hide the GPU on Windows
function Invoke-Helper([string]$cmd, [string[]]$extra = @()) {
    Use-Cpu
    $ErrorActionPreference = "Continue"
    $text = & $Py -B scripts\qwen_test\tune_candidate.py $cmd @Common @extra
    $code = $LASTEXITCODE
    $ErrorActionPreference = "Stop"
    $obj = ($text | Select-Object -Last 1) | ConvertFrom-Json
    if ($code -ne 0) { Write-Host "REFUSED ($cmd): $($obj.refused)"; exit 2 }
    return $obj
}
function Invoke-Train([string]$what, [string[]]$a) {
    Write-Host ("{0} {1}: {2} -B scripts\distill\train.py {3}" -f (Get-Date -Format "HH:mm:ss"), $what, $Py, ($a -join " "))
    if ($DryRun) { return }
    $ErrorActionPreference = "Continue"
    & $Py -B scripts\distill\train.py @a
    $code = $LASTEXITCODE
    $ErrorActionPreference = "Stop"
    if ($code -ne 0) {
        if ($script:LookLog) { Save-FailedLook $what }
        Write-Host "STOP: $what failed (exit $code); nothing else was run"; exit 3
    }
}
function Save-Commit([string[]]$files, [string]$msg) {
    Write-Host "git add $($files -join ' '); git commit -m `"$msg`""
    if ($DryRun) { return }
    & git add -- @files
    & git commit -m $msg -- @files
    if ($LASTEXITCODE -ne 0) { Write-Host "STOP: git commit failed"; exit 3 }
}
# -Look only: every look commit goes to origin at once (never with force), so a local reset cannot hide a spent look
$script:LookLog = ""; $script:LookBranch = ""
function Push-Look {
    Write-Host "git push origin HEAD:refs/heads/$($script:LookBranch)"
    if ($DryRun) { return }
    $ErrorActionPreference = "Continue"
    & git push --quiet origin "HEAD:refs/heads/$($script:LookBranch)"
    $code = $LASTEXITCODE
    $ErrorActionPreference = "Stop"
    if ($code -ne 0) {
        Write-Host "STOP: git push failed. The look is committed here and NOT on origin. Run: git push origin $($script:LookBranch)"
        Write-Host "Then run the same -Look command again: it resumes at evaluate, or refuses if the look is complete."
        exit 3
    }
}
function Save-FailedLook([string]$what) {
    & git diff --quiet HEAD -- $script:LookLog
    if ($LASTEXITCODE -eq 0) { return }   # the step was refused before it wrote to the log
    Save-Commit @($script:LookLog) "$Id looks log: $what failed"
    Push-Look
}

# the queue's gate (scripts/distill/queue_c2c5.ps1 on qwen-c2c5): under WDDM nvidia-smi lists desktop apps with [N/A];
# a listed process is a compute job when its memory is a number or its name is a model runner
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

$Plan = Invoke-Helper "plan"
if (-not $Plan.args) { Write-Host "REFUSED: $($Plan.main_manifest) does not exist (the queue has not trained $Id)"; exit 2 }
$A = $Plan.args

# ------------------------------------------------------------------ -RecordNotRun
if ($RecordNotRun) {
    if ($DryRun) { Write-Host "dry run: would copy $($Plan.not_run_src) -> $($Plan.not_run) and commit it"; exit 0 }
    $r = Invoke-Helper "record-not-run"
    Write-Host "$Id not_run: $($r.reason)"
    Save-Commit @($Plan.not_run) "$Id not_run on TUNE selection (queue record)"
    Write-Host "Push: git push origin qwen-select"
    exit 0
}

# ------------------------------------------------------------------ -Look (one logged look)
if ($Look) {
    $s = Invoke-Helper "look-state" @("--cleared", $Cleared)
    Write-Host "look state: $($s.state) (HEAD $($s.head) = origin/$($s.branch), cleared $($s.cleared)); TUNE, model selection, not a test"
    $script:LookLog = $Plan.log; $script:LookBranch = $s.branch
    Use-Cpu
    if ($s.state -eq "truth") {
        Invoke-Train "TUNE truth read ($Id)" (@($A.truth) + @("--cleared", $Cleared, "--c1-root", $C1Root))
        Save-Commit @($Plan.record, $Plan.log) "$Id TUNE truth record (look log)"
        Push-Look
    }
    Invoke-Train "TUNE evaluate ($Id)" (@($A.evaluate) + @("--cleared", $Cleared))
    Save-Commit @($Plan.report, $Plan.log) "$Id TUNE eval (TUNE, model selection, not a test)"
    Push-Look
    if ($DryRun) { Write-Host "dry run: nothing read, run, committed or pushed" } else { Write-Host "$Id look complete, committed and pushed to origin/$($s.branch)" }
    exit 0
}

# ------------------------------------------------------------------ default: predict + freeze, then STOP
$c = Invoke-Helper "precheck"
Write-Host ("precheck {0}: {1} {2}{3}, readout {4}; data {5}...; adapter {6}...; TRAIN {7} / TUNE {8}; OOF fallbacks {9}" -f `
    $Id, $c.model_path, $c.target_mode, $(if ($c.quant4) { " NF4" } else { "" }), $c.readout, $c.data_sha256.Substring(0, 12),
    $c.adapter_sha256.Substring(0, 12), $c.train_rows, $c.tune_rows, $c.oof_fallbacks)

$pred = Join-Path $Repo $Plan.pred; $predMan = Join-Path $Repo $Plan.pred_manifest
if ((Test-Path $pred) -and (Test-Path $predMan)) {
    $pm = Get-Content $predMan -Raw | ConvertFrom-Json
    if ($pm.adapter_sha256 -ne $c.adapter_sha256) { Write-Host "STOP: $($Plan.pred) was made by another adapter"; exit 2 }
    Write-Host "TUNE predictions exist ($($pm.n), fallbacks $($pm.fallbacks)): kept"
} elseif ((Test-Path $pred) -or (Test-Path $predMan)) {
    Write-Host "STOP: $($Plan.pred) or its manifest exists without the other: look at it, do not delete it blindly"; exit 2
} else {
    $g = Get-Gate
    Write-Host (Format-Gate $g)
    if ($DryRun) {
        Invoke-Train "TUNE predict on the GPU ($Id)" @($A.predict)
    } else {
        $lastNote = Get-Date "2000-01-01"
        while ($true) {
            $g = Get-Gate
            if ($g.ok) {
                Start-Sleep -Seconds 120   # a queue run that was about to start shows up by now
                $g = Get-Gate
                if ($g.ok) { break }
            }
            if (((Get-Date) - $lastNote).TotalMinutes -ge 30) { Write-Host ((Get-Date -Format "HH:mm:ss") + " waiting; " + (Format-Gate $g)); $lastNote = Get-Date }
            Start-Sleep -Seconds 300
        }
        Write-Host (Format-Gate $g)
        Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue   # the GPU is wanted for this step only
        Invoke-Train "TUNE predict on the GPU ($Id)" @($A.predict)
        Use-Cpu
    }
}
Use-Cpu
Invoke-Train "freeze ($Id, format 2, before any truth read)" @($A.freeze)
Save-Commit @($Plan.freeze) "$Id TUNE inputs freeze v2 (before any TUNE truth read)"
if ($DryRun) { Write-Host "dry run: nothing started, written or committed"; exit 0 }
Write-Host "STOP. $Id is frozen. Push: git push origin qwen-select"
Write-Host "Do NOT run -Look until an independent review has cleared this code; then: .\scripts\qwen_test\tune_candidate.ps1 -Id $Id -Look -Cleared <full 40-character SHA>"
exit 0
