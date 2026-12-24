"""Keeps a measurement out of everyone else's way: it starts only on a free machine and stops itself, never another
process, as soon as anyone else needs the GPU or the processor."""
import os
import subprocess
import time
from xml.etree import ElementTree
from datetime import datetime, timedelta, timezone
from pathlib import Path

import psutil

# Desktop utilities that hold a GPU context without computing.
IDLE_PROGRAMS = {"icue.exe"}
BUSY_CPU_PERCENT = 20.0
BUSY_GPU_PERCENT = 10
POLL_SECONDS = 2.0


class SlotClosed(Exception):
    """The machine is needed elsewhere, or the slot is over. Nothing measured so far may be used."""


# The hours the owner of the machine gave to measurements, in its local time.
WINDOW_HOURS = (1, 5)


def window_end(needed=timedelta(0), now=None):
    """When tonight's window ends. Raise SlotClosed outside it, or when less than NEEDED is left."""
    now = now or datetime.now().astimezone()
    end = now.replace(hour=WINDOW_HOURS[1], minute=0, second=0, microsecond=0)
    if now.hour < WINDOW_HOURS[0] or now + needed >= end:
        raise SlotClosed(f"measurements run from {WINDOW_HOURS[0]:02}:00 to {WINDOW_HOURS[1]:02}:00 local time and need {needed} here")
    return end


class SlotGuard:
    def __init__(self, gpu_id, hold_file, end):
        self.gpu_id, self.hold_file, self.end = gpu_id, Path(hold_file), end

    def foreign_gpu_processes(self, own):
        """How many other programs use the GPU. Only the number: names and paths would end up in public logs."""
        # The XML process table includes graphics (G), compute (C) and mixed (C+G) clients.
        done = subprocess.run(["nvidia-smi", f"--id={self.gpu_id}", "-q", "-x"], text=True, capture_output=True)
        if done.returncode != 0:
            raise SlotClosed("nvidia-smi could not list the GPU's processes")
        try:
            processes = ElementTree.fromstring(done.stdout).find("./gpu/processes")
        except ElementTree.ParseError:
            raise SlotClosed("nvidia-smi returned an invalid GPU report") from None
        if processes is None or (processes.text or "").strip():
            raise SlotClosed("nvidia-smi did not provide the GPU process list")
        foreign = set()
        for entry in processes.findall("process_info"):
            pid = entry.findtext("pid", "").strip()
            name = entry.findtext("process_name", "").strip().replace("\\", "/").rsplit("/", 1)[-1].lower()
            if not pid.isdigit():
                raise SlotClosed("nvidia-smi did not identify a GPU process")
            if int(pid) not in own and name not in IDLE_PROGRAMS:
                foreign.add(int(pid))
        return len(foreign)

    def other_gpus_busy(self):
        """Whether another card computes. Desktop programs keep a context there, so its load decides, not its process list."""
        done = subprocess.run(["nvidia-smi", "--query-gpu=uuid,utilization.gpu", "--format=csv,noheader,nounits"], text=True, capture_output=True)
        if done.returncode != 0:
            raise SlotClosed("nvidia-smi could not read the load of the other cards")
        loads = [line.split(",") for line in done.stdout.splitlines() if "," in line]
        return any(uuid.strip() != self.gpu_id and not (load.strip().isdigit() and int(load) <= BUSY_GPU_PERCENT) for uuid, load in loads)

    def closed(self):
        if self.hold_file.exists():
            return "the hold file exists"
        if datetime.now(timezone.utc) >= self.end:
            return "the slot is over"
        others = self.foreign_gpu_processes({p.pid for p in _tree(os.getpid())})
        return f"{others} other program(s) use the GPU" if others else None

    def require_free(self):
        reason = self.closed() or ("another card is busy" if self.other_gpus_busy() else None)
        if reason is None and (busy := psutil.cpu_percent(interval=2.0)) > BUSY_CPU_PERCENT:
            reason = f"the processor is {busy:.0f}% busy"
        if reason:
            raise SlotClosed(reason)

    def run(self, command, **options):
        """Run COMMAND and return its exit code. Stop it and raise SlotClosed when anyone else needs the machine."""
        child = subprocess.Popen(command, **options)
        try:
            busy_samples, seen = 0, {}
            previous = time.monotonic(), psutil.cpu_times(), 0.0
            while True:
                try:
                    code = child.wait(POLL_SECONDS)
                    if reason := self.closed():
                        raise SlotClosed(reason)
                    return code
                except subprocess.TimeoutExpired:
                    pass
                tree = _tree(os.getpid())
                for process in tree:
                    try:
                        times = process.cpu_times()
                        seen[process.pid] = times.user + times.system
                    except psutil.Error:
                        pass
                reason = self.closed()
                current = time.monotonic(), psutil.cpu_times(), sum(seen.values())
                elapsed = (current[0] - previous[0]) * psutil.cpu_count()
                busy = sum(getattr(current[1], f) - getattr(previous[1], f) for f in ("user", "system"))
                others = 100 * (busy - (current[2] - previous[2])) / elapsed
                previous = current
                # Two samples in a row: a single one can be a short background task.
                busy_samples = busy_samples + 1 if others > BUSY_CPU_PERCENT or self.other_gpus_busy() else 0
                if reason is None and busy_samples >= 2:
                    reason = f"other programs use {others:.0f}% of the processor, or another card"
                if reason:
                    raise SlotClosed(reason)
        finally:
            if child.poll() is None:
                _stop(child)


def _tree(pid):
    try:
        root = psutil.Process(pid)
        return [root, *root.children(recursive=True)]
    except psutil.Error:
        return []


def _stop(child):
    """Stop the measurement this guard started and the processes it started itself."""
    for process in reversed(_tree(child.pid)):
        try:
            process.kill()
        except psutil.Error:
            pass
    child.wait()
