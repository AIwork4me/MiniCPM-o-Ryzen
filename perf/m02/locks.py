"""Resource locks for a worktree that more than one agent may drive (Windows Codex and ZCode both
work here), so that a compile never overlaps a measurement and two measurements never share the GPU.

    from locks import acquire, release, builders, holders
    lk = acquire("BENCH", "T02-002-agent", wait_s=0)   # raises Locked
    ...
    release(lk)

Lock files live in <worktree>/.local/m02/locks/<RESOURCE>.lock (local, never committed) and hold
one JSON line: resource, agent, purpose, pid, started. Creating the file is the atomic step
(O_EXCL). A lock whose pid no longer exists is stale and gets removed by the next taker. The
environment name M02_AGENT (default "agent") says who holds it; builders() additionally lists
compiler processes by name, so a benchmark is also protected against a build that never took the
lock. Nothing here stops a process: it only waits, or refuses with a message naming the holder.
"""
import ctypes
import json
import os
import subprocess as sp
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / ".local" / "m02" / "locks"
RESOURCES = ("BENCH", "BUILD", "CPU")
COMPILERS = ("ninja.exe", "clang++.exe", "clang.exe", "clang-cl.exe", "clang-linker-wrapper.exe", "ld.lld.exe", "lld-link.exe", "cl.exe", "link.exe")
k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.OpenProcess.restype = ctypes.c_void_p


class Locked(RuntimeError):
    pass


def agent():
    return os.environ.get("M02_AGENT") or "agent"


def alive(pid):
    h = k32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    try:
        code = ctypes.c_ulong()
        return not (k32.GetExitCodeProcess(ctypes.c_void_p(h), ctypes.byref(code)) and code.value != 259)
    finally:
        k32.CloseHandle(ctypes.c_void_p(h))


def _tasklist():
    """Process table as (name, pid) rows, or None when it could not be read: an unreadable table must
    never look like an idle machine (a benchmark once started on a failed tasklist)."""
    try:
        out = sp.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True, timeout=60, encoding="utf-8", errors="replace").stdout
    except (OSError, sp.TimeoutExpired):
        return None
    if len(out) < 200:          # an empty or truncated table means the command failed
        return None
    rows = []
    for line in out.splitlines():
        parts = [p.strip('"') for p in line.split('","')]
        if len(parts) > 1 and parts[1].isdigit():
            rows.append((parts[0], int(parts[1])))
    return rows


def builders():
    """pids of compiler processes anywhere on the machine (a build in progress, whoever started it)."""
    rows = _tasklist()
    return [-1] if rows is None else sorted(pid for name, pid in rows if name.lower() in COMPILERS)


def screensavers():
    """Running screensavers (*.scr), e.g. ASUS "OLED Care Screensaver.scr": a user program that
    burns CPU cores and the GPU's 3D engine until the user returns. Never stopped by us; a benchmark
    waits for it to go away and refuses to measure on top of it."""
    rows = _tasklist()
    return ["0:process table unreadable"] if rows is None else [f"{pid}:{name}" for name, pid in rows if name.lower().endswith(".scr")]


def read(resource):
    path = DIR / (resource + ".lock")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def holders():
    return {r: read(r) for r in RESOURCES if read(r)}


def _clear_stale(path, info):
    if info and info.get("pid") and not alive(info["pid"]):
        try:
            path.unlink()
            return True
        except OSError:
            pass
    return False


def acquire(resource, purpose, wait_s=0, extra=None):
    """Take RESOURCE for purpose; wait up to wait_s seconds for a live holder; raise Locked otherwise."""
    if resource not in RESOURCES:
        raise ValueError(resource)
    DIR.mkdir(parents=True, exist_ok=True)
    path = DIR / (resource + ".lock")
    deadline = time.monotonic() + wait_s
    while True:
        info = read(resource)
        if info and _clear_stale(path, info):
            info = None
        if info is None:
            payload = {"resource": resource, "agent": agent(), "purpose": purpose, "pid": os.getpid(),
                       "started": time.strftime("%Y-%m-%d %H:%M:%S"), **(extra or {})}
            try:
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                continue  # lost a race: loop and see who won
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")
            return path
        if time.monotonic() >= deadline:
            raise Locked(f"{resource} is held by {info.get('agent')} for '{info.get('purpose')}' (pid {info.get('pid')}, since {info.get('started')}); "
                         f"{path}. Wait for it or pass a longer wait.")
        time.sleep(5)


def release(path):
    """Remove our own lock file; never touch a lock that names another live pid."""
    try:
        info = json.loads(path.read_text(encoding="utf-8"))
        if info.get("pid") != os.getpid() and alive(info.get("pid") or 0):
            return False
        path.unlink()
        return True
    except (OSError, ValueError):
        return False


def wait_then_acquire_build(purpose, wait_s=3600):
    """For build(): first wait until no benchmark holds BENCH (or a build holds BUILD), then take BUILD."""
    DIR.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + wait_s
    while True:
        bench = read("BENCH")
        if bench and _clear_stale(DIR / "BENCH.lock", bench):
            bench = None
        if bench is None:
            try:
                return acquire("BUILD", purpose, wait_s=0)
            except Locked:
                pass  # another build holds BUILD: keep waiting, the GPU bench waits for it too
        if time.monotonic() >= deadline:
            who = read("BENCH") or read("BUILD") or {}
            raise Locked(f"still held: {who.get('resource')} by {who.get('agent')} for '{who.get('purpose')}' since {who.get('started')}")
        time.sleep(5)


def wait_no_builders(wait_s=0):
    """Wait until no compiler process runs; return the pids still running after wait_s."""
    deadline = time.monotonic() + wait_s
    while True:
        pids = builders()
        if not pids or time.monotonic() >= deadline:
            return pids
        time.sleep(5)


def cpu_jobs():
    """Live holders of CPU: a quantization, export or calibration that takes most cores and memory
    (not a compiler, so builders() would not see it) and would skew any measurement running beside it."""
    info = read("CPU")
    if info and _clear_stale(DIR / "CPU.lock", info):
        info = None
    return [info] if info else []


def run_under(resource, purpose, cmd):
    """Run cmd as a child under RESOURCE (waiting out a live holder) and always release afterwards."""
    path = acquire(resource, purpose, wait_s=86400)
    try:
        return sp.call(cmd)
    finally:
        release(path)


if __name__ == "__main__":
    #   python perf/m02/locks.py status
    #   python perf/m02/locks.py CPU "quark XINT8 half A" -- cmd /c q.bat vpm_v04_quark.py ...
    import sys
    if len(sys.argv) == 2 and sys.argv[1] == "status":
        print(json.dumps({**holders(), "builders": builders(), "screensavers": screensavers()}, ensure_ascii=False, indent=1))
    elif len(sys.argv) >= 4 and sys.argv[1] in RESOURCES and sys.argv[3] == "--":
        sys.exit(run_under(sys.argv[1], sys.argv[2], sys.argv[4:]))
    else:
        print(__doc__)
        print("usage: locks.py status | locks.py <BENCH|BUILD|CPU> <purpose> -- <command>")
