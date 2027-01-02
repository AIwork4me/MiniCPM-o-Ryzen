"""Supervise the existing #10 Desktop backend for a single Windows client.

An existing verified live run is borrowed, never shut down. For a new run the
pipe from our parent is the lifetime signal, including when its window crashes.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

PORTS = (19095, 8066, 46300, 8765)


def read(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def active(current, listeners, owner=None):
    info = read(current)
    if not isinstance(info, dict) or not str(info.get("folder", "")).isdecimal():
        return None
    if not all(type(info.get(k)) is int and info[k] > 0 for k in ("engine", "ui", "launcher")):
        return None
    if owner is not None and info["launcher"] != owner:
        return None
    for port in PORTS:
        if listeners(port) != [info["engine" if port == 19095 else "ui"]]:
            return None
    return current.parent / str(info["folder"])


def ready(folder):
    data = read(folder / "ready.json")
    return (isinstance(data, dict) and data.get("mode") == "live"
            and all(data.get(k) is True for k in ("adminWeb", "localConfig", "toolActive"))
            and not (folder / "stop").exists())


def supervise(current, listeners, closing, start):
    occupied = any(listeners(port) for port in PORTS)
    if occupied:
        folder = active(current, listeners)
        if not folder or not ready(folder):
            raise RuntimeError("Port occupied or other run not ready. No process stopped.")
        print("ATTACHED", flush=True)
        while not closing.wait(1):
            if active(current, listeners) != folder or not ready(folder):
                raise RuntimeError("Borrowed Desktop stopped")
        return

    if closing.is_set():
        return
    child = start()
    announced = False
    try:
        while child.poll() is None:
            if closing.wait(0.35):
                return
            folder = active(current, listeners, child.pid)
            if folder and ready(folder):
                if not announced:
                    print("OWNED", flush=True)
                    announced = True
            elif announced:
                raise RuntimeError("Local Desktop lost a listener")
        raise RuntimeError("Desktop exited with code " + str(child.returncode))
    finally:
        # Never kill by name or stop a different launcher's run. A close during
        # model validation waits until the launcher creates its private run.
        while child.poll() is None:
            folder = active(current, listeners, child.pid)
            if folder:
                (folder / "stop").touch(exist_ok=True)
            time.sleep(0.4)


def main():
    root = Path.cwd()
    if sys.platform != "win32" or not (root / "desktop_first.py").is_file():
        raise RuntimeError("Select the Windows PR #10 worktree containing desktop_first.py")
    sys.path.insert(0, str(root))
    from perf.e000.run_e000 import listeners
    first = root / ".local/first"
    first.mkdir(parents=True, exist_ok=True)
    closing = threading.Event()

    def lifetime():
        try:
            os.read(sys.stdin.fileno(), 1)
        finally:
            closing.set()

    threading.Thread(target=lifetime, daemon=True).start()

    def start():
        cmd = [sys.executable, "-u", str(root / "desktop_first.py"), "--no-open"]
        for key, option in (("CPMO_PERF_HOME", "--perf-home"), ("CPMO_DESKTOP", "--desktop"),
                            ("CPMO_MODELS", "--models")):
            if os.environ.get(key):
                cmd.extend([option, os.environ[key]])
        with (first / "native-start.log").open("ab") as log:
            return subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log,
                                    stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)

    supervise(first / "current.json", listeners, closing, start)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("ERROR " + str(exc), file=sys.stderr, flush=True)
        sys.exit(1)
