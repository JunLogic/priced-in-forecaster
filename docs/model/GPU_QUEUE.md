# The GPU queue

A small program (the supervisor) runs GPU jobs one after another on the RTX 3080, with nobody watching. It keeps working when a
Claude session ends, hits a usage limit or crashes. It stands aside for the live experiment and for Arjun's games.

**After a reboot it does not start by itself.** This one line starts it. It is safe to repeat: if it already runs, it says so.

    & "C:\Users\user\AppData\Local\Programs\Python\Python312\python.exe" E:\priced-in-pc\gpu_queue\app\gpuq.py start

Every session should run that line and then this one:

    & "C:\Users\user\AppData\Local\Programs\Python\Python312\python.exe" E:\priced-in-pc\gpu_queue\app\gpuq.py status

`status` says what runs, what waits and why, and ends with exit code 1 if the supervisor is not running. A job that was cut off
by a reboot, a crash or a pause goes on from its last checkpoint. Below, `gpuq` stands for the long part of those lines.

## Add a job

    gpuq add --name lora-4b-s0 --note "LoRA on outcomes, seed 0" --cwd E:\priced-in-pc\priced-in-model --output runs/s0/done.json --max-minutes 240 --env PYTHONPATH=E:\priced-in-pc\priced-in-model\src -- E:\priced-in-pc\priced-in\.venv\Scripts\python.exe scripts/model/train.py --seed 0 --out runs/s0

Everything after `--` is the program. Or write the same as a JSON file and run `gpuq add FILE.json`:

| field | meaning | default |
|---|---|---|
| `name` | letters, digits, dot, dash, underscore; used once | required |
| `argv`, `cwd` | the program as a list of texts, and the folder it runs in | required |
| `expected_output` | a file the job writes at its very end. Success = exit code 0 **and** this file is new | required |
| `resume_argv` | the command from the second start on | the same command resumes |
| `env` | extra environment variables | none |
| `priority` | higher goes first | 50 |
| `max_minutes` | running time over all starts; then the job fails for good | 120 |
| `min_free_mib` | free GPU memory it needs before it starts | 8500 |
| `depends_on` (`--after A,B`) | jobs that must be done first | none |
| `max_retries` | more tries after a crash or a hang | 2 |
| `stall_minutes` | no output for this long = it hangs (0 = never) | 30 |
| `max_shared_mib` | fail if more GPU memory than this spills into normal memory (very slow) | only shown |

The job gets `HF_HOME`, `HF_HUB_OFFLINE=1`, UTF-8 and unbuffered output. **Set `PYTHONPATH` to your worktree's `src`**: the
shared Python otherwise loads another checkout. A job may not touch `priced-in-launch74`.

**The job must be able to resume.** Save a checkpoint regularly and check the stop request at every step:

    from gpuq_job import should_stop, progress, STOPPED      # the queue puts this file on the path
    progress(f"step {step}/{total} loss {loss:.3f}")         # the line on the status page
    if should_stop():
        save_checkpoint()                                     # within 90 seconds
        sys.exit(STOPPED)                                     # "saved, start me again later"

Without the helper: the variable `GPUQ_STOP_FILE` names a file; when it exists, save and exit with code 75. After 90 seconds the
queue ends the job's own processes, and only the work since its last checkpoint is lost.

## Pause, stop, repair

| command | effect |
|---|---|
| create `E:\priced-in-pc\GPU_PAUSE.txt` | the job saves and stops; the GPU is free within two minutes. Move the file away and the job goes on. |
| `gpuq pause`, `gpuq resume` | the same without the file. `resume` never removes Arjun's file. |
| `gpuq stop-after-current`, `gpuq stop` | end the supervisor after the current job, or as soon as that job has saved |
| `gpuq cancel NAME`, `gpuq retry NAME` | take a job off; put a failed or stopped job back |
| `gpuq list` | every job and its state |

A job's state is the folder its file is in: `pending`, `running`, `done`, `failed`, `stopped` under `E:\priced-in-pc\gpu_queue`. A
failing job is tried again after a minute or more and others may run in between; after three failures it is `failed` and the
queue goes on. Jobs that depend on it are shown as blocked until it is retried and done. Logs: `logs\NAME.log`,
`logs\supervisor.log`, and `logs\heartbeat.log` (a line every 30 seconds).

## The live experiment comes first

Pilot days are 24 and 28 December and 1, 5, 9 and 13 January, plus the mid-week day 27 December. They were checked against the
scheduled tasks on 23 December. The queue also reads those tasks every 30 seconds, without changing them, and follows a moved date.

- **24 and 27 December:** the last start is just before 10:00. At 10:15 the job is asked to stop. By 10:30 the GPU is free, and
  the check is written to `supervisor.log` and `status`.
- **The other pilot days:** nothing starts from midnight, and a job from the day before is stopped at 10:15.
- **Nothing starts again until that day's run has finished.** That means `pilot_logs\day.log` shows that the run started that day
  and `ended with exit code 0`, five minutes have passed, and no pilot task or program is running.
- If the run ended with another exit code, the queue waits until 00:30 the next day, because the run may be started again.
- **If the log has no end line, the queue stays stopped**, for days if needed. This happened on 20 December, when the PC was
  restarted during the run. The same holds if the run never started although its task was on. A person who has checked that the
  day is over releases it with `gpuq release-day 2026-12-24 --reason "why"`. Agents: ask Arjun or the lead first.
- If the mid-week tasks are switched off on 27 December, the queue stays stopped that day unless it is released. 28 December is a
  pilot day too, so it then waits for that run.
- A pilot task that is running stops the job at once on any day. If the tasks cannot be read, nothing starts.
- If the supervisor dies, Windows ends its job with it, so no job can run on into the experiment unwatched.

It also starts nothing while E: has under 185 GB free (as Windows shows it), and stops a job under 175 GB. If a job needs the
memory, it asks ollama to unload its model with the normal API call, never while the pilot runs. It cannot stop another program
from using ollama during a job; then both get slow, and `status` shows the shared GPU memory growing.

## Where the code lives

The supervisor runs from **`E:\priced-in-pc\gpu_queue\app`**: read-only copies with their hashes in `VERSION.json`. `start` refuses
if one was changed. Edit the source in `scripts/gpu_queue/`, run `tests/test_gpu_queue.py`, commit, then `gpuq stop`,
`python scripts\gpu_queue\gpuq.py install`, and `gpuq start`. The old copy is kept as `app_old_...`.

For `GOOD_MORNING.html`: `gpuq html` prints the piece of the page, or in Python:

    import sys; sys.path.insert(0, r"E:\priced-in-pc\gpu_queue\app"); from gpuq_core import html_fragment; html_fragment()

## What was tested (23 December 2026)

- With a fake clock and small real processes: success, crash, hang with a child process, pause, resume after a kill, time limit,
  hard stop, dependencies, full disk, ollama, second supervisor, old lock.
- Smoke-tested on the GPU with a small training job of 100 seconds: `GPU_PAUSE.txt` freed the card in 9 seconds and the job went
  on from its checkpoint. After the supervisor was killed, its job was gone 2 seconds later, and the next supervisor continued it.
- Rehearsed with the real tasks, log and GPU and a shifted clock: the stop of 24 December.
- Not tested: a real reboot, a real pilot day, or a job of many hours.
