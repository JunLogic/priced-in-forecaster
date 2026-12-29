# Launch the prompt v4 overnight queue (EXPLORATORY, dev set only), detached from VS Code via WMI.
# Resumable: re-running skips tasks already written to runs\signal_test\prompt_v4\queue\V*.jsonl.
# Progress: E:\priced-in-pc\prompt_v4_progress.json   Log: E:\priced-in-pc\prompt_v4.log
$worktree = "E:\priced-in-pc\priced-in-signal"
$pythonw = "E:\priced-in-pc\priced-in\.venv\Scripts\pythonw.exe"
$cmd = "`"$pythonw`" -I `"$worktree\scripts\signal_test\pv4_launch.py`" scripts.signal_test.prompt_v4 --queue"
$result = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine = $cmd; CurrentDirectory = $worktree
}
if ($result.ReturnValue -ne 0) { throw "Win32_Process.Create failed with $($result.ReturnValue)" }
"Launcher PID $($result.ProcessId). The worker PID appears in E:\priced-in-pc\prompt_v4_progress.json."
