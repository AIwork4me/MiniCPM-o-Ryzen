"""System-side sampler for M02 runs: per-second CPU/GPU/NPU/memory counters around one engine process.

    python perf/m02/collect_metrics.py --pid <engine pid> --out .local/m02/runs/<run>/metrics.csv [--interval 1]
    python perf/m02/collect_metrics.py --summarize metrics.csv [--load load.json --pid <engine pid>]

Columns: t_s, cpu_total_pct, cpu_engine_pct, ws_mb, private_mb, threads, gpu_engine_pct (all engines of the
engine pid summed; the 8060S has several compute engines, so >100 means more than one engine busy),
gpu_3d_pct (whole adapter: compositor/browser noise), gpu_mem_dedicated_mb, gpu_mem_shared_mb,
engine_adapter (LUID the engine's engines live on), foreign_pct (every other process summed on that
same adapter: this is the contamination that matters), other_adapter_pct (every other process summed on
the other adapters, e.g. the NPU or a virtual display: shared-bandwidth noise only),
busy (semicolon list pid:luid:engtype:pct above 1%, any process, NPU workloads included; pid 4 "System" carries the
kernel's copy-engine work for the engine's shared memory and is kept out of the foreign sums).
Read-only: one Get-Counter window per sample plus Get-Process CPU-time deltas; no ETW session, no debugger,
no injected code. run_bench.py starts it for every trial so each latency number has a load profile.
"""
import argparse
import json
import re
import statistics
import subprocess as sp
import threading
import time
from pathlib import Path

PS = r'''
[Console]::OutputEncoding=[Text.Encoding]::UTF8
$ErrorActionPreference="SilentlyContinue"
$pid_=%PID%
$c=Get-Counter "\GPU Engine(*)\Utilization Percentage","\GPU Adapter Memory(*)\Dedicated Usage","\GPU Adapter Memory(*)\Shared Usage" -SampleInterval 1 -MaxSamples 2
$s=$c[-1].CounterSamples
$eng=$s | ? {$_.Path -match "gpu engine"}
$cpu=(Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter "Name='_Total'").PercentProcessorTime
$mem=$s | ? {$_.Path -match "gpu adapter memory"}
$p=Get-Process -Id $pid_
$rx=[regex]'pid_(\d+)_luid_(0x[0-9a-f]+_0x[0-9a-f]+)_phys_\d+_eng_\d+_engtype_(\w+)'
$mine=@($eng | ? {$_.InstanceName -match "pid_$($pid_)_" } | % { $rx.Match($_.InstanceName).Groups[2].Value } | Sort-Object -Unique)
$adapter=if($mine.Count -gt 0){$mine[0]}else{""}
$foreign=0.0; $other=0.0
$busy=@()
foreach($e in $eng){
  $m=$rx.Match($e.InstanceName); if(-not $m.Success){continue}
  $pct=$e.CookedValue; if($pct -le 1){continue}
  $id=$m.Groups[1].Value; $luid=$m.Groups[2].Value; $et=$m.Groups[3].Value
  $busy+=($id+':'+$luid+':'+$et+':'+[math]::Round($pct,1))
  # pid 4 (System) shows the kernel's copy-engine work for shared GPU memory, i.e. the engine's own
  # traffic under GGML_HIP_NO_VMM; it stays in busy but is not a foreign load.
  if($id -ne $pid_ -and $id -ne '4'){ if($luid -eq $adapter -and $adapter -ne ''){$foreign+=$pct} else {$other+=$pct} }
}
$o=[ordered]@{
  cpu_total_pct=[math]::Round($cpu,2)
  ws_mb=if($p){[math]::Round($p.WorkingSet64/1MB)}else{$null}
  private_mb=if($p){[math]::Round($p.PrivateMemorySize64/1MB)}else{$null}
  threads=if($p){$p.Threads.Count}else{$null}
  cpu_s=if($p){$p.TotalProcessorTime.TotalSeconds}else{$null}
  gpu_engine_pct=[math]::Round((($eng | ? {$_.InstanceName -match "pid_$($pid_)_" }) | Measure-Object CookedValue -Sum).Sum,2)
  gpu_3d_pct=[math]::Round((($eng | ? {$_.InstanceName -match "engtype_3d"}) | Measure-Object CookedValue -Sum).Sum,2)
  gpu_mem_dedicated_mb=[math]::Round((($mem | ? {$_.Path -match "dedicated"}) | Measure-Object CookedValue -Sum).Sum/1MB)
  gpu_mem_shared_mb=[math]::Round((($mem | ? {$_.Path -match "shared"}) | Measure-Object CookedValue -Sum).Sum/1MB)
  engine_adapter=$adapter
  foreign_pct=[math]::Round($foreign,2)
  other_adapter_pct=[math]::Round($other,2)
  busy=@($busy)
}
$o | ConvertTo-Json -Compress -Depth 3
'''
COLUMNS = ("t_s", "cpu_total_pct", "cpu_engine_pct", "ws_mb", "private_mb", "threads", "gpu_engine_pct", "gpu_3d_pct",
           "gpu_mem_dedicated_mb", "gpu_mem_shared_mb", "engine_adapter", "foreign_pct", "other_adapter_pct", "busy")
# A foreign process on the engine's own adapter at or above this share invalidates a run; on other
# adapters (NPU, virtual display) only shared memory bandwidth / power can couple, so the bar is higher.
FOREIGN_SAME_ADAPTER_PCT = 5.0
FOREIGN_OTHER_ADAPTER_PCT = 20.0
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
                    f.write(",".join(str(v) for v in (round(now - t0, 1), row.get("cpu_total_pct"), engine_cpu, row.get("ws_mb"), row.get("private_mb"),
                                                        row.get("threads"), row.get("gpu_engine_pct"), row.get("gpu_3d_pct"), row.get("gpu_mem_dedicated_mb"),
                                                        row.get("gpu_mem_shared_mb"), row.get("engine_adapter"), row.get("foreign_pct"),
                                                        row.get("other_adapter_pct"), ";".join(row.get("busy") or []))) + "\n")
                    f.flush()
                stop.wait(interval)

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    return thread


def _col(rows, i):
    return [float(r[i]) for r in rows if len(r) > i and r[i] not in ("", "None")]


def summarize(path, engine_pid=None):
    rows = [l.split(",") for l in Path(path).read_text(encoding="utf-8").splitlines()[1:] if l.strip()]
    out = {"samples": len(rows), "columns": list(COLUMNS)}
    for i, name in enumerate(COLUMNS[1:10], 1):
        xs = _col(rows, i)
        if xs:
            xs.sort()
            out[name] = {"median": round(statistics.median(xs), 1), "p95": round(xs[int(0.95 * (len(xs) - 1))], 1)}
    gpu = _col(rows, 6)
    if gpu:
        out["gpu_engine_gt80_fraction"] = round(sum(1 for g in gpu if g > 80) / len(gpu), 3)
        out["gpu_engine_lt5_fraction"] = round(sum(1 for g in gpu if g < 5) / len(gpu), 3)
    adapters = sorted(set(r[10] for r in rows if len(r) > 10 and r[10]))
    out["engine_adapters"] = adapters
    foreign = _col(rows, 11)
    other = _col(rows, 12)
    out["foreign_same_adapter_pct"] = {"median": round(statistics.median(foreign), 2) if foreign else None,
                                       "max": round(max(foreign), 2) if foreign else None,
                                       "samples_ge_threshold": sum(1 for v in foreign if v >= FOREIGN_SAME_ADAPTER_PCT)}
    out["other_adapter_pct"] = {"median": round(statistics.median(other), 2) if other else None, "max": round(max(other), 2) if other else None,
                                "samples_ge_threshold": sum(1 for v in other if v >= FOREIGN_OTHER_ADAPTER_PCT)}
    # Every foreign pid seen above 1%: which adapter and engine it used, and its peak.
    who = {}
    for r in rows:
        if len(r) <= 13:
            continue
        for item in r[13].split(";"):
            parts = item.split(":")
            if len(parts) != 4 or (engine_pid is not None and parts[0] == str(engine_pid)):
                continue
            key = parts[0] + ":" + parts[1]
            hit = who.setdefault(key, {"pid": parts[0], "adapter": parts[1], "engines": set(), "max_pct": 0.0, "samples": 0})
            hit["engines"].add(parts[2])
            hit["max_pct"] = max(hit["max_pct"], float(parts[3]))
            hit["samples"] += 1
    out["foreign_processes"] = [{"pid": v["pid"], "adapter": v["adapter"], "engines": sorted(v["engines"]), "max_pct": v["max_pct"],
                                 "samples": v["samples"], "same_adapter_as_engine": v["adapter"] in adapters}
                                for v in sorted(who.values(), key=lambda v: -v["max_pct"])]
    out["contaminated"] = bool(out["foreign_same_adapter_pct"]["samples_ge_threshold"] or out["other_adapter_pct"]["samples_ge_threshold"])
    out["thresholds"] = {"same_adapter_pct": FOREIGN_SAME_ADAPTER_PCT, "other_adapter_pct": FOREIGN_OTHER_ADAPTER_PCT}
    return out


def name_pids(summary):
    """Attach the executable name to each foreign pid so a report never says just a number."""
    pids = [f["pid"] for f in summary.get("foreign_processes", [])]
    if not pids:
        return summary
    try:
        run = sp.run(["powershell", "-NoProfile", "-Command",
                      "Get-CimInstance Win32_Process | ? { @(" + ",".join(pids) + ") -contains $_.ProcessId } | "
                      "select ProcessId,Name,CreationDate,CommandLine | ConvertTo-Json -Compress"],
                     capture_output=True, text=True, timeout=60, encoding="utf-8", errors="replace")
        text = run.stdout.strip()
        info = json.loads(text) if text.startswith("[") else ([json.loads(text)] if text else [])
        by = {str(i["ProcessId"]): i for i in info if isinstance(i, dict)}
        for f in summary["foreign_processes"]:
            i = by.get(f["pid"])
            if i:
                f["name"] = i.get("Name")
                f["started"] = i.get("CreationDate")
                f["command"] = (i.get("CommandLine") or "")[:200]
    except (OSError, sp.TimeoutExpired, json.JSONDecodeError):
        pass
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pid", type=int)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--seconds", type=float, help="stop after this many seconds")
    parser.add_argument("--summarize", type=Path, help="print a summary of an existing CSV and exit")
    parser.add_argument("--load", type=Path, help="with --summarize: also write the summary here as load.json")
    args = parser.parse_args()
    if args.summarize:
        summary = name_pids(summarize(args.summarize, args.pid))
        print(json.dumps(summary, ensure_ascii=False))
        if args.load:
            args.load.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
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
        print(json.dumps(summarize(args.out, args.pid), ensure_ascii=False))


if __name__ == "__main__":
    main()
