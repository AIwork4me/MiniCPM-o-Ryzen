"""M02 cold-start benchmark runner. One engine process per trial (explicit environment, private R1
runtime, dedicated port, listener PID check, loaded-module evidence), then a schedule of replay
sessions against that process so A/B pairs share one warm process and alternate.

    python perf/m02/run_bench.py --bin DIR --src DIR --sessions warm:agent,chat,agent,chat,agent,chat
        --packet .local/m02/packets/002-speed-main.json --work 002-speed --label B0-002 [--port 19295]
        [--runtime R1] [--set KEY=VALUE ...] [--server-arg ARG ...] [--interval 1000] [--dry-run]

Session codes: chat (fc=false, Video Chat), agent (fc=true, Video Agent), warm:<mode> = warmup not
counted. Evidence lands in .local/m02/runs/<time>-<label>/ and stays local; the printed JSON is scrubbed.
Reuses the E000 runner's process/runtime helpers instead of copying them.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess as sp
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("run_e000", ROOT / "perf" / "e000" / "run_e000.py")
e000 = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(ROOT))
spec.loader.exec_module(e000)
perf, r = e000.perf, e000.r

OUT = r.HOME / "m02" / "runs"
PORT = 19295
SESSION = re.compile(r"^(warm:)?(chat|agent)$")


def schedule(codes):
    out = []
    for code in codes.split(","):
        m = SESSION.match(code.strip())
        if not m:
            raise ValueError("Bad session code: " + code)
        out.append({"mode": m.group(2), "warm": bool(m.group(1))})
    return out


def gpu_busy(sample_s=2):
    """Share of any compute/3D engine busy during a short window, by adapter, for the validity flag."""
    cmd = (f"$s=(Get-Counter '\\GPU Engine(*)\\Utilization Percentage' -SampleInterval 1 -MaxSamples {sample_s + 1})[-1];"
           "$s.CounterSamples | ? {$_.CookedValue -gt 0.5} | % { [ordered]@{pid=([regex]::Match($_.InstanceName,'pid_(\\d+)')).Groups[1].Value;"
           "adapter=([regex]::Match($_.InstanceName,'luid_(0x[0-9a-f]+_0x[0-9a-f]+)')).Groups[1].Value;"
           "engtype=([regex]::Match($_.InstanceName,'engtype_(\\w+)')).Groups[1].Value;pct=[math]::Round($_.CookedValue,2)} }"
           " | ConvertTo-Json -Compress")
    try:
        run = sp.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True, timeout=60,
                     encoding="utf-8", errors="replace")
        text = run.stdout.strip()
        if not text:
            return []
        return json.loads(text) if text.startswith("[") else [json.loads(text)]
    except (OSError, sp.TimeoutExpired, json.JSONDecodeError):
        return []


def bench(folder, work, mode, warm, reps, interval, timeout, quiet):
    env = dict(os.environ, M02_BENCH_PORT=str(args.port), M02_BENCH_QUIET=str(quiet))
    cmd = ["node", "perf/m02/bench.mjs", str(folder), work, mode, str(warm), str(reps), str(interval)]
    with (folder / f"client-{mode}-{warm}-{reps}.log").open("wb") as log:
        try:
            return sp.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=sp.STDOUT, timeout=timeout).returncode
        except sp.TimeoutExpired:
            return -1


def trial(args):
    if args.port < 1024 or args.port > 65535:
        raise ValueError("Bad port")
    sessions = schedule(args.sessions)
    if not e000.REFERENCE.is_file():
        raise FileNotFoundError("default_ref_audio.wav")
    sdk = args.sdk.resolve()
    app_dir, runtime = e000.stage_runtime(args.runtime, args.bin.resolve(), sdk)
    env = e000.child_env(sdk, args.set, os.environ)
    packet = args.packet.resolve()
    identity = {
        "label": args.label, "runtime": runtime, "exe_sha256": perf.sha(app_dir / e000.EXE),
        "exe_bytes": (app_dir / e000.EXE).stat().st_size,
        "src": {"head": r.git(args.src, "rev-parse", "HEAD"),
                "numstat_sha256": hashlib.sha256(r.git(args.src, "diff", "--numstat", "HEAD").encode()).hexdigest()},
        "command": e000.command(Path("<bin>"), Path("<models>"), args.port, args.server_arg),
        "toggles": dict(kv.split("=", 1) for kv in args.set), "vendor_env": e000.vendor_keys(env),
        "input_sha256": perf.sha(packet), "reference_sha256": perf.sha(e000.REFERENCE),
        "work": args.work, "sessions": sessions, "interval_ms": args.interval, "port": args.port,
        "runner_sha256": perf.sha(Path(__file__)), "bench_sha256": perf.sha(ROOT / "perf/m02/bench.mjs"),
        "fc_bench_sha256": perf.sha(ROOT / "scripts/fc-bench.mjs"), "engines_running": e000.engines(),
        "gpu_busy_before": gpu_busy(), "repo_head": r.git(ROOT, "rev-parse", "HEAD")}
    if args.dry_run:
        print(json.dumps(e000.scrub(identity), ensure_ascii=False, indent=2))
        return None
    if e000.listeners(args.port):
        raise RuntimeError(f"Port {args.port} already has a listener: {e000.listeners(args.port)}")
    deadline = time.monotonic() + args.wait_idle
    while [e for e in e000.engines() if e not in identity["engines_running"]] and time.monotonic() < deadline:
        time.sleep(5)
    folder = OUT / (str(time.time_ns()) + "-" + re.sub(r"[^A-Za-z0-9._-]", "_", args.label))
    folder.mkdir(parents=True)
    print("Private run directory:", folder, flush=True)
    shutil.copy2(packet, folder / "inputs.json")
    result = {"label": args.label, "phases": {}, "sessions": []}
    perf.write(folder / "identity.json", e000.scrub(identity))
    cmd = e000.command(app_dir, args.models.resolve(), args.port, args.server_arg)
    with (folder / "server.log").open("wb") as log:
        proc = e000.Child(cmd, args.src, env, log)
        try:
            proc.pump(0.2)
            result["phases"]["spawn"] = proc.runtime(app_dir, sdk, "spawn")
            result["health_s"] = e000.wait_health(proc, args.port, args.health)
            if result["health_s"] is None:
                result["failure"] = "engine exited before /health"
            else:
                proc.pump(0.2)
                result["listener_pids"] = e000.listeners(args.port)
                result["phases"]["health"] = proc.runtime(app_dir, sdk, "health")
                if result["listener_pids"] != [proc.pid]:
                    result["failure"] = "listener is not the engine process"
                else:
                    result["memory_mb"] = [{"t": 0, **(proc.memory_mb() or {})}]
                    if args.metrics:
                        sampler = importlib.util.module_from_spec(importlib.util.spec_from_file_location(
                            "collect_metrics", ROOT / "perf" / "m02" / "collect_metrics.py"))
                        sampler.__spec__.loader.exec_module(sampler)
                        sampling = threading.Event()
                        sampler.start(proc.pid, folder / "metrics.csv", args.metrics_interval, sampling)
                    for n, s in enumerate(sessions):
                        box = {}
                        started = time.monotonic()
                        worker = threading.Thread(target=lambda s=s, n=n, box=box: box.update(
                            code=bench(folder, args.work, s["mode"], 0, 1, args.interval, args.timeout, args.quiet)))
                        worker.start()
                        while worker.is_alive() and proc.exit is None:
                            proc.pump(0.2)
                            if time.monotonic() - started >= 5 * len(result["memory_mb"]) and proc.exit is None:
                                result["memory_mb"].append({"t": 5 * len(result["memory_mb"]), **(proc.memory_mb() or {})})
                        worker.join(5)
                        path = folder / f"session-{s['mode']}-0.json"
                        row = {"n": n, "mode": s["mode"], "warm": s["warm"], "client_exit": box.get("code", -1),
                               "seconds": round(time.monotonic() - started, 1)}
                        if path.is_file():
                            data = json.loads(path.read_text(encoding="utf-8"))
                            data["warm"] = s["warm"]
                            perf.write(folder / f"session-{n:02d}-{s['mode']}.json", data)
                            path.unlink()
                            summary_path = folder / f"summary-{s['mode']}.json"
                            summary_path.unlink(missing_ok=True)
                            row.update(completed=data.get("completed"), failure=data.get("failure"), init_ms=data.get("init_ms"), session_config=data.get("session_config"),
                                       summary=data.get("summary"), plain_audio=data.get("plain_audio"),
                                       done_events=data.get("done_events"), counts=data.get("counts"))
                        result["sessions"].append(row)
                        print(json.dumps(e000.scrub({k: v for k, v in row.items() if k not in ("counts", "done_events")}), ensure_ascii=False)[:1500], flush=True)
                        if not row.get("completed"):
                            result["failure"] = f"session {n} ({s['mode']}) failed"
                            break
                        if proc.exit is not None:
                            break
                    result["stage_completed"] = all(s.get("completed") for s in result["sessions"]) and len(result["sessions"]) == len(sessions) and proc.exit is None
                proc.pump(args.settle if proc.exit is None else 0)
                if args.metrics:
                    sampling.set()
                    time.sleep(1)
                    result["metrics"] = sampler.summarize(folder / "metrics.csv")
        finally:
            proc.terminate()
            result["exit_code"] = proc.exit
            if proc.exit is not None and proc.exit > 0x7FFFFFFF:
                result["exit_hex"] = f"0x{proc.exit & 0xFFFFFFFF:08X}"
            result["phases"]["exit"] = proc.runtime(app_dir, sdk, "exit") if proc.exit is None else {"modules": []}
    result["gpu_busy_after"] = gpu_busy()
    prof = [line for line in (folder / "server.log").read_text(encoding="utf-8", errors="replace").splitlines() if "[prof]" in line]
    (folder / "prof.txt").write_text("\n".join(prof), encoding="utf-8")
    perf.write(folder / "result.json", e000.scrub(result))
    brief = [{k: v for k, v in s.items() if k != "counts"} for s in result["sessions"]]
    print(json.dumps(e000.scrub({"label": args.label, "health_s": result.get("health_s"), "stage_completed": result.get("stage_completed"),
                                 "failure": result.get("failure"), "exit_code": result.get("exit_code"), "prof_lines": len(prof),
                                 "sessions": brief}), ensure_ascii=False)[:6000])
    for name, phase in result["phases"].items():
        print(name + ": " + ", ".join(f"{m['name']}[{m['category']} {m['version'] or '-'}]" for m in phase["modules"] if m["name"] != e000.EXE))
    return folder


def main():
    global args
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bin", type=Path, required=True, help="build directory holding bin/" + e000.EXE)
    parser.add_argument("--src", type=Path, required=True, help="engine source tree used as the server cwd")
    parser.add_argument("--runtime", default="R1", choices=("R0", "R1"))
    parser.add_argument("--sessions", default="warm:agent,chat,agent", help="comma list of chat|agent|warm:chat|warm:agent")
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--work", default="002-speed")
    parser.add_argument("--label", default="bench")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--interval", type=int, default=1000)
    parser.add_argument("--quiet", type=int, default=10000, help="chat mode: close after this many ms without events")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--server-arg", action="append", default=[])
    parser.add_argument("--sdk", type=Path, default=r.HOME / "toolchain" / "rocm")
    parser.add_argument("--models", type=Path, default=r.HOME / "models")
    parser.add_argument("--timeout", type=int, default=600, help="per session")
    parser.add_argument("--health", type=int, default=300)
    parser.add_argument("--settle", type=float, default=3)
    parser.add_argument("--wait-idle", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--metrics", action="store_true", help="sample CPU/GPU/NPU/memory counters of the engine into metrics.csv")
    parser.add_argument("--metrics-interval", type=float, default=1.0)
    args = parser.parse_args()
    trial(args)


if __name__ == "__main__":
    main()
