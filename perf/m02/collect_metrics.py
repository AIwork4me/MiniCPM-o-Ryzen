"""System-side sampler for M02 runs: per-second CPU/GPU/NPU/memory counters around one engine process.

    python perf/m02/collect_metrics.py --pid <engine pid> --out .local/m02/runs/<run>/metrics.csv [--interval 1]
    python perf/m02/collect_metrics.py --summarize metrics.csv

Columns: t_s, cpu_total_pct, cpu_engine_pct, ws_mb, private_mb, threads, gpu_engine_pct (all engines of the
engine pid summed; the 8060S has several compute engines, so >100 means more than one engine busy),
gpu_3d_pct (whole adapter: compositor/browser noise), gpu_mem_dedicated_mb, gpu_mem_shared_mb,
busy (semicolon list pid:engtype:pct above 1%, any process, NPU workloads included).
Read-only: one Get-Counter window per sample plus Get-Process CPU-time deltas; no ETW session, no debugger,
no injected code. run_bench.py can start it per trial so every latency number has a load profile.
"""
import argparse
import json
import subprocess as sp
import statistics
import threading
import time
from pathlib import Path

PS = r'''
[Console]::OutputEncoding=[Text.Encoding]::UTF8
$ErrorActionPreference="SilentlyContinue"
$pid_=%PID%
$c=Get-Counter "\GPU Engine(*)\Utilization Percentage","\GPU Adapter Memory(*)\Dedicated Usage","\GPU Adapter Memory(*)\Shared Usage","\Processor(_Total)\% Processor Time" -SampleInterval 1 -MaxSamples 2
$s=$c[-1].CounterSamples
$eng=$s | ? {$_.Path -match "gpu engine"}
$cpu=($s | ? {$_.Path -match "processor"})[0].CookedValue
$mem=$s | ? {$_.Path -match "gpu adapter memory"}
$p=Get-Process -Id $pid_
$o=[ordered]@{
  cpu_total_pct=[math]::Round($cpu,2)
  ws_mb=if($p){[math]::Round($p.WorkingSet64/1MB)}else{$null}
  private_mb=if($p){[math]::Round($p.PrivateMemorySize64/1MB)}else{$null}
  threads=if($p){$p.Threads.Count}else{$null}
  cpu_s=if($p){$p.TotalProcessorTime.TotalSeconds}else{$null}
  gpu_engine_pct=[math]::Round((($eng | ? {$_.InstanceName -match "pid_$pid__"}) | Measure-Object CookedValue -Sum).Sum,2)
  gpu_3d_pct=[math]::Round((($eng | ? {$_.InstanceName -match "engtype_3d"}) | Measure-Object CookedValue -Sum).Sum,2)
  gpu_mem_dedicated_mb=[math]::Round((($mem | ? {$_.Path -match "dedicated"}) | Measure-Object CookedValue -Sum).Sum/1MB)
  gpu_mem_shared_mb=[math]::Round((($mem | ? {$_.Path -match "shared"}) | Measure-Object CookedValue -Sum).Sum/1MB)
  busy=@($eng | ? {$_.CookedValue -gt 1} | % { ([regex]::Match($_.InstanceName,'pid_(\d+)')).Groups[1].Value+':'+([regex]::Match($_.InstanceName,'engtype_(\w+)')).Groups[1].Value+':'+[math]::Round($_.CookedValue,1) })
}
$o | ConvertTo-Json -Compress
'''
COLUMNS = ("t_s", "cpu_total_pct", "cpu_engine_pct", "ws_mb", "private_mb", "threads", "gpu_engine_pct", "gpu_3d_pct",
           "gpu_mem_dedicated_mb", "gpu_mem_shared_mb", "busy")
CORES = __import__("os").cpu_count() or 1


def sample(pid):
    try:
        run = sp.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", PS.replace("%PID%", str(pid))],
                     capture_output=True, text=True, timeout=60, encoding="utf-8", errors="replace")
        lines = [l for l in run.stdout.strip().splitlines() if l.startswith("{")]
        return json.loads(lines[-1]) if lines else None
    except (OSError, sp.TimeoutExpired, json.JSONDecodeError, IndexError):
        return None


def start(pid, out, interval=1.0, stop=None):
    """Background sampler; call stop.set() when the trial ends. Returns the thread."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    stop = stop or threading.Event()

    def loop():
        t0, last_cpu, last_t = time.monotonic(), None, None
        with out.open("w", encoding="utf-8") as f:
            f.write(",".join(COLUMNS) + "\n")
            while not stop.is_set():
                row = sample(pid)
                now = time.monotonic()
                if row:
                    engine_cpu = ""
                    if last_cpu is not None and row.get("cpu_s") is not None and now > last_t:
                        engine_cpu = round(100 * (row["cpu_s"] - last_cpu) / (now - last_t) / CORES, 2)
                    if row.get("cpu_s") is not None:
                        last_cpu, last_t = row["cpu_s"], now
                    busy = ";".join(row.get("busy") or [])
                    f.write(",".join(str(v) for v in (round(now - t0, 1), row.get("cpu_total_pct"), engine_cpu, row.get("ws_mb"),
                                                      row.get("private_mb"), row.get("threads"), row.get("gpu_engine_pct"),
                                                      row.get("gpu_3d_pct"), row.get("gpu_mem_dedicated_mb"), row.get("gpu_mem_shared_mb"), busy)) + "\n")
                    f.flush()
                stop.wait(interval)

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    return thread


def summarize(path):
    rows = [l.split(",") for l in Path(path).read_text(encoding="utf-8").splitlines()[1:] if l.strip()]
    out = {"samples": len(rows)}
    for i, name in enumerate(COLUMNS[1:10], 1):
        xs = sorted(float(r[i]) for r in rows if len(r) > i and r[i] not in ("", "None"))
        if xs:
            out[name] = {"median": round(statistics.median(xs), 1), "p95": round(xs[int(0.95 * (len(xs) - 1))], 1)}
    gpu = [float(r[6]) for r in rows if len(r) > 6 and r[6] not in ("", "None")]
    if gpu:
        out["gpu_engine_gt80_fraction"] = round(sum(1 for g in gpu if g > 80) / len(gpu), 3)
        out["gpu_engine_lt5_fraction"] = round(sum(1 for g in gpu if g < 5) / len(gpu), 3)
    others = set()
    for r in rows:
        for item in (r[10].split(";") if len(r) > 10 and r[10] else []):
            if item and not item.startswith(str(rows and r[0]) and ""):
                others.add(item.split(":")[0])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pid", type=int)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--seconds", type=float, help="stop after this many seconds")
    parser.add_argument("--summarize", type=Path, help="print a summary of an existing CSV and exit")
    args = parser.parse_args()
    if args.summarize:
        print(json.dumps(summarize(args.summarize)))
        return
    if not (args.pid and args.out):
        raise SystemExit("--pid and --out are required")
    stop = threading.Event()
    thread = start(args.pid, args.out, args.interval, stop)
    try:
        while thread.is_alive() and not (args.seconds and args.seconds <= 0):
            time.sleep(0.5)
            if args.seconds:
                args.seconds -= 0.5
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        thread.join(10)
        print(json.dumps(summarize(args.out)))


if __name__ == "__main__":
    main()
