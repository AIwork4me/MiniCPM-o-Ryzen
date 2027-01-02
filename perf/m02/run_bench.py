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


def model_digest(models):
    """SHA256 of the main GGUF from the ledger's hash cache (keyed by path); None when never hashed."""
    cache = r.HOME / "m02" / "model_hashes.json"
    main = models / "MiniCPM-o-5_5-Q4_K_M.gguf"
    if cache.is_file():
        hit = json.loads(cache.read_text(encoding="utf-8")).get(str(main))
        if hit:
            return hit["sha256"]
    return None


def load_record(folder, summary, result, identity, engine_pid, build_overlap=False):
    """Before / during / after load picture of one trial and the validity verdict derived from it.
    Only the trial's own engine is exempt: any other process on a compute engine counts as foreign,
    including the user's resident Desktop engine if it were ever busy. All three phases must be
    present and no compile may have overlapped: a missing snapshot or a missing continuous record is
    not a clean window."""
    adapter = (summary.get("engine_adapters") or [None])[0] if summary else None
    snaps = []
    phases = {"before": identity.get("gpu_busy_before") is not None, "after": result.get("gpu_busy_after") is not None,
              "during": bool(summary) and int(summary.get("samples") or 0) > 0}
    for phase, rows in (("before", identity.get("gpu_busy_before") or []), ("after", result.get("gpu_busy_after") or [])):
        for r in rows:
            same = adapter is None or r.get("adapter") == adapter
            snaps.append({**r, "phase": phase, "same_adapter_as_engine": same})
    same_hot = [s for s in snaps if s["same_adapter_as_engine"] and str(s.get("pid")) != str(engine_pid) and float(s.get("pct") or 0) >= 5]
    other_hot = [s for s in snaps if not s["same_adapter_as_engine"] and str(s.get("pid")) != str(engine_pid) and float(s.get("pct") or 0) >= 20]
    during = bool(summary and summary.get("contaminated"))
    complete = all(phases.values())
    return {"engine_adapter": adapter, "snapshots": snaps, "during": summary or None, "phases": phases, "monitoring_complete": complete,
            "build_overlap": bool(build_overlap),
            "contaminated": bool(same_hot or other_hot or during or build_overlap) or not complete, "hot_snapshots": [*same_hot, *other_hot]}


def gpu_busy(sample_s=2):
    """Share of any compute/3D engine busy during a short window, by adapter, for the validity flag.
    [] = sampled and idle; None = the counter could not be read (never the same as idle)."""
    cmd = (f"$s=(Get-Counter '\\GPU Engine(*)\\Utilization Percentage' -SampleInterval 1 -MaxSamples {sample_s + 1})[-1];"
           "$s.CounterSamples | ? {$_.CookedValue -gt 0.5} | % { [ordered]@{pid=([regex]::Match($_.InstanceName,'pid_(\\d+)')).Groups[1].Value;"
           "adapter=([regex]::Match($_.InstanceName,'luid_(0x[0-9a-f]+_0x[0-9a-f]+)')).Groups[1].Value;"
           "engtype=([regex]::Match($_.InstanceName,'engtype_(\\w+)')).Groups[1].Value;pct=[math]::Round($_.CookedValue,2)} }"
           " | ConvertTo-Json -Compress")
    try:
        run = sp.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True, timeout=60,
                     encoding="utf-8", errors="replace")
        text = run.stdout.strip()
        if run.returncode != 0:
            return None
        if not text:
            return []
        return json.loads(text) if text.startswith("[") else [json.loads(text)]
    except (OSError, sp.TimeoutExpired, json.JSONDecodeError):
        return None


def bench(folder, work, mode, warm, reps, interval, timeout, quiet, inputs=None):
    env = dict(os.environ, M02_BENCH_PORT=str(args.port), M02_BENCH_QUIET=str(quiet), M02_BENCH_SLICES=str(args.slices),
               M02_BENCH_MAX_EVENTS=str(args.max_events))
    if inputs:
        env["M02_BENCH_INPUTS"] = str(inputs)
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
    # extra DLLs an experiment links against (ONNX Runtime and its execution providers): copied beside
    # the engine, outside runtime.json, so the staged HIP runtime record stays what it was
    extra_dlls = {}
    for dll_dir in args.dll_dir:
        for dll in sorted(Path(dll_dir).glob("*.dll")):
            if (app_dir / dll.name).is_file():
                continue
            shutil.copy2(dll, app_dir / dll.name)
            extra_dlls[dll.name] = {"sha256": perf.sha(app_dir / dll.name), "bytes": (app_dir / dll.name).stat().st_size}
    env = e000.child_env(sdk, args.set, os.environ)
    packet = args.packet.resolve()
    packet_inputs = json.loads(packet.read_text(encoding="utf-8")) if packet.is_file() else []
    # one session must survive the whole replay plus drain: 8 x the cadence span (the engine may run
    # several times slower than real time), never less than the old 600 s
    if args.timeout is None:
        args.timeout = max(600, (len(packet_inputs) * args.interval // 1000) * 8 + 120)
    identity = {
        "label": args.label, "runtime": runtime, "exe_sha256": perf.sha(app_dir / e000.EXE),
        "exe_bytes": (app_dir / e000.EXE).stat().st_size,
        "src": {"head": r.git(args.src, "rev-parse", "HEAD"),
                "numstat_sha256": hashlib.sha256(r.git(args.src, "diff", "--numstat", "HEAD").encode()).hexdigest()},
        "command": e000.command(Path("<bin>"), Path("<models>"), args.port, args.server_arg),
        "toggles": dict(kv.split("=", 1) for kv in args.set), "vendor_env": e000.vendor_keys(env),
        "input_sha256": perf.sha(packet), "reference_sha256": perf.sha(e000.REFERENCE), "model_sha256": model_digest(args.models),
        "work": args.work, "sessions": ([{"mode": args.warm_mode or sessions[0]["mode"], "warm": True, "warm_packet": True}] if args.warm_packet else []) + sessions,
        "interval_ms": args.interval, "port": args.port, "timeout_s": args.timeout, "max_events": args.max_events, "warm_packet_sha256": perf.sha(args.warm_packet) if args.warm_packet else None,
        "runner_sha256": perf.sha(Path(__file__)), "bench_sha256": perf.sha(ROOT / "perf/m02/bench.mjs"),
        "agent": os.environ.get("M02_AGENT") or "agent", "slices": args.slices,
        "fc_bench_sha256": perf.sha(ROOT / "scripts/fc-bench.mjs"), "engines_running": e000.engines(),
        "gpu_busy_before": gpu_busy(), "repo_head": r.git(ROOT, "rev-parse", "HEAD"), "extra_dlls": extra_dlls}
    if args.dry_run:
        print(json.dumps(e000.scrub(identity), ensure_ascii=False, indent=2))
        return None
    if e000.listeners(args.port):
        raise RuntimeError(f"Port {args.port} already has a listener: {e000.listeners(args.port)}")
    # Another agent may share this worktree and the GPU. Never measure on top of a compile, of
    # another agent's engine, or inside another agent's benchmark: wait up to --wait-idle for them,
    # then refuse with the name of the holder instead of producing a skewed number.
    import locks
    deadline = time.monotonic() + args.wait_idle
    clean_since = None
    while time.monotonic() < deadline:
        busy = locks.wait_no_builders(0) or [e for e in e000.engines() if e not in identity["engines_running"]] or (
            [locks.read("BENCH")] if locks.read("BENCH") else []) or ([] if args.functional else locks.screensavers()) or locks.cpu_jobs()
        if not busy:
            # the OLED screensaver relaunches itself: only start after 20 s without it, never in a gap
            clean_since = clean_since if clean_since is not None else time.monotonic()
            if time.monotonic() - clean_since >= 20:
                break
        else:
            clean_since = None
        time.sleep(5)
    still_builds = locks.wait_no_builders(0)
    others = [e for e in e000.engines() if e not in identity["engines_running"]]
    scr = locks.screensavers()
    cpu = locks.cpu_jobs()
    if still_builds or others or locks.read("BENCH") or cpu or (scr and not args.functional):
        raise RuntimeError("GPU/CPU not idle for a measurement: compilers=%s other engines=%s bench lock=%s cpu jobs=%s screensaver=%s (wait-idle=%s s)" % (
            still_builds, others, locks.read("BENCH"), [j.get("purpose") for j in cpu], scr, args.wait_idle))
    # The window is clean now: the "before" picture is taken here, not when the runner started
    # waiting (it may have waited minutes beside a compile or the screensaver, and that picture
    # would have shown them). None = counter unreadable, which load_record reports as a missing phase.
    identity["gpu_busy_before"] = gpu_busy()
    lock = locks.acquire("BENCH", args.label, wait_s=0, extra={"work": args.work, "port": args.port})
    folder = OUT / (str(time.time_ns()) + "-" + re.sub(r"[^A-Za-z0-9._-]", "_", args.label))
    folder.mkdir(parents=True)
    print("Private run directory:", folder, flush=True)
    shutil.copy2(packet, folder / "inputs.json")
    # --functional: the run answers "is the behaviour correct" (per-unit metrics mapping, tool calls,
    # mode switches, mode-safety) and never a timing question; compare_results grades it INVALID.
    result = {"label": args.label, "functional_only": bool(args.functional), "phases": {}, "sessions": []}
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
                    sampler = importlib.util.module_from_spec(importlib.util.spec_from_file_location(
                        "collect_metrics", ROOT / "perf" / "m02" / "collect_metrics.py"))
                    sampler.__spec__.loader.exec_module(sampler)
                    sampling = threading.Event()
                    if args.metrics:
                        sampler.start(proc.pid, folder / "metrics.csv", args.metrics_interval, sampling)
                    warm_failed = False
                    if args.warm_packet:
                        # a short warm-up session from another packet, same process, never counted
                        shutil.copy2(args.warm_packet.resolve(), folder / "warm-inputs.json")
                        wmode = args.warm_mode or sessions[0]["mode"]
                        wtimeout = max(600, (len(json.loads(args.warm_packet.read_text(encoding="utf-8"))) * args.interval // 1000) * 8 + 120)
                        wcode = bench(folder, args.work, wmode, 0, 1, args.interval, wtimeout, args.quiet, folder / "warm-inputs.json")
                        wpath = folder / f"session-{wmode}-0.json"
                        wrow = {"n": 0, "mode": wmode, "warm": True, "client_exit": wcode, "warm_packet": True}
                        if wpath.is_file():
                            wdata = json.loads(wpath.read_text(encoding="utf-8"))
                            wdata["warm"] = True
                            perf.write(folder / f"session-00-{wmode}.json", wdata)
                            wpath.unlink()
                            (folder / f"summary-{wmode}.json").unlink(missing_ok=True)
                            wrow.update(completed=wdata.get("completed"), failure=wdata.get("failure"), init_ms=wdata.get("init_ms"),
                                        session_config=wdata.get("session_config"), summary=wdata.get("summary"))
                        result["sessions"].append(wrow)
                        print(json.dumps(e000.scrub({k: v for k, v in wrow.items() if k not in ("summary",)}), ensure_ascii=False)[:600], flush=True)
                        if not wrow.get("completed"):
                            result["failure"] = "warm-up session failed"
                            warm_failed = True
                    for n, s in enumerate([] if warm_failed else sessions):
                        n = n + (1 if args.warm_packet else 0)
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
                    result["stage_completed"] = all(s.get("completed") for s in result["sessions"]) and len(result["sessions"]) == len(sessions) + (1 if args.warm_packet else 0) and proc.exit is None
                proc.pump(args.settle if proc.exit is None else 0)
                if args.metrics:
                    sampling.set()
                    time.sleep(1)
                    result["metrics"] = sampler.name_pids(sampler.summarize(folder / "metrics.csv", proc.pid))
        finally:
            proc.terminate()
            result["exit_code"] = proc.exit
            if proc.exit is not None and proc.exit > 0x7FFFFFFF:
                result["exit_hex"] = f"0x{proc.exit & 0xFFFFFFFF:08X}"
            result["phases"]["exit"] = proc.runtime(app_dir, sdk, "exit") if proc.exit is None else {"modules": []}
            result["load_during_build"] = bool(locks.wait_no_builders(0))
            locks.release(lock)
    # The engine is gone: the "after" picture is taken now and the load record is derived from all
    # three phases. (Before 2027-01-02 load.json was written inside the try block, before
    # gpu_busy_after existed, so its "after" phase was always empty.)
    result["gpu_busy_after"] = gpu_busy()
    result["load"] = load_record(folder, result.get("metrics"), result, identity, proc.pid, bool(result.get("load_during_build")))
    perf.write(folder / "load.json", e000.scrub(result["load"]))
    prof = [line for line in (folder / "server.log").read_text(encoding="utf-8", errors="replace").splitlines() if "[prof]" in line]
    (folder / "prof.txt").write_text("\n".join(prof), encoding="utf-8")
    perf.write(folder / "result.json", e000.scrub(result))
    brief = [{k: v for k, v in s.items() if k != "counts"} for s in result["sessions"]]
    print(json.dumps(e000.scrub({"label": args.label, "health_s": result.get("health_s"), "stage_completed": result.get("stage_completed"),
                                 "failure": result.get("failure"), "exit_code": result.get("exit_code"), "prof_lines": len(prof),
                                 "load_valid": not (result.get("load") or {}).get("contaminated"), "sessions": brief}), ensure_ascii=False)[:6000])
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
    parser.add_argument("--timeout", type=int, default=None,
                        help="per session, seconds; default: max(600, 8 x the input cadence span + 120) so a 30-minute replay is not cut at 10 minutes")
    parser.add_argument("--warm-packet", type=Path, help="run one warm-up session from this packet in the same process before the measured sessions (for long replays)")
    parser.add_argument("--warm-mode", choices=("chat", "agent"), help="mode of the warm-up session (default: the first measured session's mode)")
    parser.add_argument("--max-events", type=int, default=200000,
                        help="client event rows kept per session (M02_BENCH_MAX_EVENTS); the default 20000 truncated a 30-minute replay")
    parser.add_argument("--health", type=int, default=300)
    parser.add_argument("--settle", type=float, default=3)
    parser.add_argument("--wait-idle", type=int, default=0,
                        help="seconds to wait for other agents' builds/benchmarks and for a running screensaver before refusing")
    parser.add_argument("--functional", action="store_true",
                        help="functional validation only (metrics mapping, tool calls, mode switches): start despite a running screensaver; "
                             "still refuses compilers, other engines and the BENCH lock; the result is marked functional_only")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--metrics", action=argparse.BooleanOptionalAction, default=True,
                        help="sample CPU/GPU/NPU/memory counters of the engine into metrics.csv and write load.json (default on)")
    parser.add_argument("--metrics-interval", type=float, default=1.0)
    parser.add_argument("--dll-dir", action="append", default=[], metavar="DIR",
                        help="copy every *.dll of DIR next to the engine before it starts (repeatable)")
    parser.add_argument("--slices", type=int, default=0, help="session max_slice_nums (0 = the Desktop default of 1; the Mac reference sends 2)")
    args = parser.parse_args()
    trial(args)


if __name__ == "__main__":
    main()
