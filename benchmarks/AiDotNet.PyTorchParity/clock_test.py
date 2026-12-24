"""Prove on the real machine that a killed job cannot leave the graphics clock locked. Started by speed-receipts.yml.

  lock     measure the free clock, lock it, check it under load, and start the watchdog a second time. The workflow then
           cancels the job, which therefore never releases the clock itself.
  verify   in the next job: the clock must still be locked after the first watchdog's wait would have ended, and free after
           the second one's. Both together show that a second start restarts the wait and that the release needs no job.

The clock is released at once, and the test is inconclusive, when anyone else needs the card."""
import argparse
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import run_matrix
from slot_guard import SlotClosed, SlotGuard, window_end

# How long the watchdog waits (Install-ClockTasks.ps1 -MaximumMinutes), and how long after its first start the second is.
WAIT = timedelta(minutes=60)
RESTART_AFTER = timedelta(minutes=10)
MARGIN = timedelta(minutes=3)


def start_task(name):
    subprocess.run(["schtasks.exe", "/run", "/tn", name], check=True, capture_output=True)


def last_start(name):
    """When Windows last started the task."""
    script = ("$s = New-Object -ComObject Schedule.Service; $s.Connect(); "
              f"$s.GetFolder('\\').GetTask('{name}').LastRunTime.ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ss+00:00')")
    return datetime.fromisoformat(subprocess.check_output(["pwsh", "-NoProfile", "-Command", script], text=True).strip())


def clock_under_load(guard):
    guard.require_free()
    return run_matrix.gpu_clock_probe(os.environ.copy(), guard)["medianSmClock"]


def is_locked(clock, target):
    return abs(clock / target - 1) <= run_matrix.CLOCK_TOLERANCE


def wait_until(moment, guard):
    """Wait, and raise SlotClosed as soon as anyone else needs the card."""
    while (left := (moment - datetime.now(moment.tzinfo)).total_seconds()) > 0:
        if reason := guard.closed():
            raise SlotClosed(reason)
        time.sleep(min(10, left))


def lock(guard, tasks, target):
    free = clock_under_load(guard)
    if free <= target * (1 + run_matrix.CLOCK_TOLERANCE):
        return f"the free clock is {free:.0f} MHz, so a release from {target} MHz could not be seen"
    result = {}
    run_matrix.lock_clocks(target, None, result)
    if result["sm"]["exitCode"] != 0:
        return "the lock was refused"
    locked = clock_under_load(guard)
    print(f"Free clock {free:.0f} MHz, locked clock {locked:.0f} MHz.", flush=True)
    if not is_locked(locked, target):
        return f"the clock is not at {target} MHz"
    wait_until(last_start(tasks + "Watchdog") + RESTART_AFTER, guard)
    start_task(tasks + "Watchdog")
    return None


def verify(guard, tasks, target, lock_result):
    if lock_result != "cancelled":
        return f"the locking job ended as '{lock_result}', not cancelled, so it proves nothing"
    first, second = last_start(tasks + "Lock"), last_start(tasks + "Watchdog")
    if second - first < RESTART_AFTER - MARGIN:
        return "the watchdog was not started a second time"
    if last_start(tasks + "Reset") > first:
        return "the reset task ran after the lock, so the watchdog proves nothing"
    wait_until(first + WAIT + MARGIN, guard)
    if datetime.now(second.tzinfo) >= second + WAIT:
        return "this job started too late to see the lock"
    still = clock_under_load(guard)
    print(f"After the first wait: {still:.0f} MHz.", flush=True)
    if not is_locked(still, target):
        return "the second start did not restart the wait"
    wait_until(second + WAIT + MARGIN, guard)
    after = clock_under_load(guard)
    print(f"After the second wait: {after:.0f} MHz.", flush=True)
    if last_start(tasks + "Reset") > first:
        return "the reset task ran after the lock, so the watchdog proves nothing"
    if after <= target * (1 + run_matrix.CLOCK_TOLERANCE):
        return "the watchdog did not release the clock"
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["lock", "verify"])
    parser.add_argument("--clock", type=int, required=True)
    parser.add_argument("--hold-file", type=Path, required=True)
    parser.add_argument("--lock-result", default="")
    arguments = parser.parse_args(argv)
    tasks = os.environ["AIDOTNET_CLOCK_TASKS"]
    problem = "stopped by an error"
    try:
        run_matrix.GPU_ID = run_matrix.sole_visible_gpu_id()
        needed = WAIT + RESTART_AFTER + 5 * MARGIN if arguments.stage == "lock" else timedelta(0)
        guard = SlotGuard(run_matrix.GPU_ID, arguments.hold_file, window_end(needed))
        problem = (lock(guard, tasks, arguments.clock) if arguments.stage == "lock"
                   else verify(guard, tasks, arguments.clock, arguments.lock_result))
    except SlotClosed as closed:
        problem = f"inconclusive, {closed}"
    finally:
        # Only a successful lock stage leaves the clock locked, for the watchdog to release.
        if problem or arguments.stage == "verify":
            start_task(tasks + "Reset")
    print(f"Clock test, {arguments.stage}: {problem or 'passed'}", flush=True)
    return 1 if problem else 0


if __name__ == "__main__":
    sys.exit(main())
