"""When the GPU queue must stand aside for the live experiment. Pure functions: the clock, the tasks and the log are arguments.

A pilot day D blocks the queue from its stop time until that day's run has FINISHED:
* 24 and 27 Dec 2026 (hard stops): jobs may run before 10:15; the last start is 10:00; the GPU must be free by 10:30.
* every other pilot day: no job starts from 00:00; a job that is still running is stopped at 10:15.
"Finished" is read from the end of pilot_logs\\day.log, where run_hidden.py writes a line when a run starts and when it ends:
* started on D and ended with exit code 0, at least 5 minutes ago -> finished;
* ended with another exit code -> somebody may start it again the same day (its plan is only valid that day), so finished at
  00:30 the next day;
* started and no end line (as on 20 Dec, when the PC was restarted) -> NOT finished: a person has to release the day;
* never started -> not finished, unless its task was Disabled and the day is over.
Whatever the log says, a pilot task that is Running stops the queue. If the tasks cannot be read, nothing starts.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta

DAY, MIDWEEK = "day", "midweek"
SCRIPT = {DAY: "pilot_day.ps1", MIDWEEK: "midweek.ps1"}
RUN_TASK = {DAY: "PricedInPilotDay", MIDWEEK: "PricedInPilotMidweek"}
PILOT_TASKS = {"PricedInPilotPull": DAY, "PricedInPilotDay": DAY, "PricedInPilotMidweekPull": MIDWEEK, "PricedInPilotMidweek": MIDWEEK}
OTHER_TASKS = ("PricedInLiveWeekly",)          # not a pilot day, but its forecasts must not compete for the PC either
FIRST_DAY = date(2026, 12, 24)
HARD_DAYS = {date(2026, 12, 24): DAY, date(2026, 12, 27): MIDWEEK}
CALENDAR = {**{FIRST_DAY + timedelta(days=4 * i): DAY for i in range(6)}, **HARD_DAYS}   # 24, 28 Dec, 1, 5, 9, 13 Jan + 27 Dec
STOP_AT, FREE_BY = time(10, 15), time(10, 30)
LAST_START = timedelta(minutes=15)             # no start in the last 15 minutes before a stop
BEFORE_TRIGGER = timedelta(minutes=105)        # 12:00 pull -> 10:15; an earlier trigger moves the stop earlier
SETTLE = timedelta(minutes=5)
BUSY = {"running", "queued"}
QUIET = {"ready", "disabled"}


@dataclass
class Task:
    state: str                                                  # as schtasks prints it, lower case; "" = could not be read
    triggers: list = field(default_factory=list)                # (first start, every n days or None, end or None)
    readable: bool = True                                       # False: a kind of trigger this file does not know

    def starts_on(self, day: date) -> list[datetime]:
        out = []
        for first, every, end in self.triggers:
            n = (day - first.date()).days
            at = datetime.combine(day, first.time())
            if n >= 0 and (n % every == 0 if every else n == 0) and (end is None or at < end):
                out.append(at)
        return out


def parse_task_xml(xml: str, state: str) -> Task:
    root = ET.fromstring(re.sub(r"^\s*<\?xml[^>]*\?>", "", xml.lstrip("\ufeff")))
    ns = root.tag[: root.tag.index("}") + 1] if root.tag.startswith("{") else ""
    task = Task(state.strip().lower())
    when = lambda e, tag: (lambda s: datetime.fromisoformat(s.strip()).replace(tzinfo=None) if s else None)(e.findtext(ns + tag))  # noqa: E731
    for trig in root.findall(f"{ns}Triggers/*"):
        if (trig.findtext(ns + "Enabled") or "true").strip().lower() == "false":
            continue
        first, end, kind = when(trig, "StartBoundary"), when(trig, "EndBoundary"), trig.tag[len(ns):]
        every = trig.findtext(f"{ns}ScheduleByDay/{ns}DaysInterval")
        if first and kind == "TimeTrigger":
            task.triggers.append((first, None, end))
        elif first and kind == "CalendarTrigger" and every:
            task.triggers.append((first, int(every), end))
        else:
            task.readable = False
    return task


def planned_today(tasks: dict, today: date) -> dict:
    """{kind: first start} of the ENABLED pilot tasks that start today."""
    out: dict = {}
    for name, kind in PILOT_TASKS.items():
        t = tasks.get(name)
        if t and t.state != "disabled":
            for at in t.starts_on(today):
                out[kind] = min(at, out.get(kind, at))
    return out


_LINE = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] run_hidden: (pilot_day\.ps1|midweek\.ps1)(.*?) (?:(started) \(process|ended with exit code (-?\d+) after)")


def last_run(log: str, day: date, kind: str):
    """The last real run of ``kind`` that started on ``day``: None, or (started, ended or None, exit code or None)."""
    run, is_open = None, False
    for m in _LINE.finditer(log):
        at = datetime.strptime(m[1], "%Y-%m-%d %H:%M:%S")
        if m[2] != SCRIPT[kind]:
            continue
        if m[4]:
            is_open = at.date() == day and "-dryrun" not in m[3].lower()
            if is_open:
                run = (at, None, None)
        elif is_open:
            run, is_open = (run[0], at, int(m[5])), False
    return run


def day_open(now: datetime, day: date, kind: str, tasks: dict, log: str) -> str | None:
    """Why the pilot day is not finished, or None when it is."""
    over = now >= datetime.combine(day + timedelta(days=1), time(0, 30))
    name = f"{day:%a %d %b}"
    run = last_run(log, day, kind)
    if run is None:
        t = tasks.get(RUN_TASK[kind])
        if over and t and t.state == "disabled":
            return None
        return f"the live run of {name} has not run yet"
    started, ended, code = run
    if ended is None:
        return f"the live run of {name} started at {started:%H:%M} and its log has no end line (still running, or cut off)"
    if code == 0:
        return None if now >= ended + SETTLE else f"the live run of {name} ended a moment ago"
    return None if over else f"the live run of {name} ended with exit code {code}; it may be started again today"


@dataclass
class Verdict:
    stop: str | None = None            # a running job must stop now
    no_start: str | None = None        # nothing may start
    next_stop: datetime | None = None  # the next time a running job must stop
    days: dict = field(default_factory=dict)


def verdict(now: datetime, tasks: dict | None, log: str | None, released=(), seen: dict | None = None) -> Verdict:
    """``seen``: {date: kind} of extra days on which an enabled pilot task was planned (remembered by the supervisor)."""
    tasks = tasks or {}
    v = Verdict()
    today = now.date()
    days = {d: {k} for d, k in CALENDAR.items()}
    for d, k in (seen or {}).items():
        if d >= FIRST_DAY:
            days.setdefault(d, set()).add(k)
    planned = planned_today(tasks, today)
    for k in planned:
        if today >= FIRST_DAY:
            days.setdefault(today, set()).add(k)
    unread = [n for n in PILOT_TASKS if not tasks.get(n) or not tasks[n].readable or tasks[n].state not in BUSY | QUIET]
    if unread:
        v.no_start = "the live experiment's scheduled tasks cannot be read (" + ", ".join(unread) + "), so nothing starts"
    for d in sorted(days):
        if d in released:
            continue
        stop_at = datetime.combine(d, STOP_AT)
        if d == today:
            stop_at = min([stop_at] + [at - BEFORE_TRIGGER for at in planned.values()])
        if d > today:
            v.next_stop = min(v.next_stop or stop_at, stop_at)
            continue
        why = [w for w in (day_open(now, d, k, tasks, log or "") for k in sorted(days[d])) if w]
        if not why:
            continue
        v.days[d] = why[0]
        if now >= stop_at:
            v.stop = v.stop or why[0]
        else:
            v.next_stop = min(v.next_stop or stop_at, stop_at)
            if d not in HARD_DAYS:
                v.no_start = v.no_start or f"today is a day of the live experiment: {why[0]}"
    if v.next_stop and now >= v.next_stop - LAST_START:
        v.no_start = v.no_start or f"the stop for the live experiment is at {v.next_stop:%H:%M}"
    busy = [n for n in (*PILOT_TASKS, *OTHER_TASKS) if tasks.get(n) and tasks[n].state in BUSY]
    if busy:
        v.stop = f"the scheduled task {busy[0]} is running"
    v.no_start = v.stop or v.no_start
    return v


def may_release(now: datetime, day: date, tasks: dict | None) -> str | None:
    """Why a person may NOT release the day yet, or None. A release says: this day's run is over, although its log does not say so."""
    if not tasks or any(not tasks.get(n) or tasks[n].state not in QUIET for n in PILOT_TASKS):
        return "a pilot task is running or cannot be read"
    if now.date() < day:
        return "that day has not come yet"
    if now < datetime.combine(day, time(14, 0)) and any(t.state != "disabled" for n, t in tasks.items() if n in PILOT_TASKS):
        return "it is before 14:00 on that day and its tasks are switched on"
    return None
