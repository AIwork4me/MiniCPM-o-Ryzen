"""Append experiment records to the M02 ledger from one or more run_bench.py run folders.

    python perf/m02/ledger.py append <run-folder> [--id B0-002] [--phase 0] [--variable "fc=true, B0-fixed"]
        [--conclusion "..."] [--adopted false] [--note "..."]
    python perf/m02/ledger.py table            # summarize the ledger as a markdown table

The record keeps identities (repo/engine commits, exe, model, input, runtime) and the per-session
summaries, never raw logs. Paths under the home directory are scrubbed.
"""
import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LEDGER = ROOT / "perf" / "m02" / "experiments.jsonl"
HOME = str(Path.home())


def scrub(value):
    if isinstance(value, dict):
        return {k: scrub(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [scrub(v) for v in value]
    if isinstance(value, str):
        return value.replace(HOME, "<home>").replace(str(ROOT), "<root>")
    return value


def model_digest(main=ROOT / ".local" / "models" / "MiniCPM-o-5_5-Q4_K_M.gguf"):
    cache = ROOT / ".local" / "m02" / "model_hashes.json"
    if cache.is_file():
        hit = json.loads(cache.read_text(encoding="utf-8")).get(str(main))
        if hit:
            return hit["sha256"]
    return None


def dist(values):
    xs = sorted(v for v in values if isinstance(v, (int, float)))
    if not xs:
        return {"n": 0}
    at = lambda q: xs[min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))]
    return {"n": len(xs), "mean": round(statistics.fmean(xs), 1), "p50": round(at(0.5), 1), "p95": round(at(0.95), 1),
            "min": round(xs[0], 1), "max": round(xs[-1], 1)}


def record(folder, args):
    identity = json.loads((folder / "identity.json").read_text(encoding="utf-8"))
    result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    sessions = []
    for s in result.get("sessions", []):
        summ = s.get("summary") or {}
        plain = s.get("plain_audio") or {}
        sessions.append({
            "n": s["n"], "mode": s["mode"], "warm": s["warm"], "completed": s.get("completed"), "failure": s.get("failure"),
            "init_ms": s.get("init_ms"), "seconds": s.get("seconds"), "session_config": s.get("session_config"),
            "sent": summ.get("sent"), "committed": summ.get("committed"), "tools": summ.get("tool_calls"),
            "valid_acked": summ.get("valid_acked"), "signal_chunks": summ.get("signal_chunks"), "issues": summ.get("issues"),
            "unit_commit_ms": summ.get("commit_ms"), "unit_start_ms": summ.get("start_ms"), "wall_clock_ms": summ.get("wall_clock_ms"),
            "generate_ms": summ.get("generate_ms"), "first_signal_ms": summ.get("signal_ms"),
            "plain_first_signal_ms": plain.get("first_signal_ms"), "plain_units_with_audio": plain.get("units_with_audio"),
            "done_events": len(s.get("done_events") or []), "event_counts": s.get("counts")})
    measured = [s for s in sessions if not s["warm"] and s.get("completed")]
    by_mode = {}
    for mode in ("chat", "agent"):
        rows = [s for s in measured if s["mode"] == mode]
        if not rows:
            continue
        def pooled(key):
            return dist([v for s in rows for v in unit_values(folder, s, key)])
        by_mode[mode] = {"sessions": len(rows), "units": sum(s["committed"] or 0 for s in rows), "unit_commit_ms": pooled("commit_ms"),
                         "unit_start_ms": pooled("start_ms"), "generate_ms": pooled("generate_ms"), "wall_clock_ms": pooled("wall_clock_ms"),
                         "first_signal_ms": pooled("signal_ms"), "valid_acked": sum(s["valid_acked"] or 0 for s in rows),
                         "tools": sum(s["tools"] or 0 for s in rows), "done_events": sum(s["done_events"] for s in rows)}
    runtime = identity.get("runtime", {})
    beside = runtime.get("beside", {})
    return scrub({
        "id": args.id or folder.name, "phase": args.phase, "variable": args.variable, "base_experiment": args.base,
        "repo_commit": identity.get("repo_head"), "engine_commit": identity["src"]["head"],
        "engine_dirty_sha256": identity["src"]["numstat_sha256"], "model_sha256": model_digest(),
        "exe_sha256": identity["exe_sha256"], "runtime_fingerprint": hashlib.sha256(json.dumps(beside, sort_keys=True).encode()).hexdigest(),
        "hardware": "ASUS ProArt PX13 · Ryzen AI Max+ 395 · Radeon 8060S gfx1151 · 128GB · NPU XDNA2",
        "software": {"os": "Windows 11 26300", "gpu_driver": "32.0.22032.6002", "rocm": "THE ROCK 10.2.0 gfx1151",
                     "runtime": runtime.get("stage") or runtime.get("mode"), "toggles": identity.get("toggles"),
                     "command": identity["command"]},
        "input_sha256": identity["input_sha256"], "work": identity.get("work"), "command": args.command,
        "runs": {"sessions": sessions, "by_mode": by_mode},
        "raw_path": str(folder), "engines_running": identity.get("engines_running"),
        "gpu_busy_before": identity.get("gpu_busy_before"), "gpu_busy_after": result.get("gpu_busy_after"),
        "health_s": result.get("health_s"), "stage_completed": result.get("stage_completed"), "failures": result.get("failure"),
        "correctness": {"valid_acked": sum(s["valid_acked"] or 0 for s in sessions), "tool_calls": sum(s["tools"] or 0 for s in sessions)},
        "quality": args.quality, "conclusion": args.conclusion, "adopted": args.adopted, "rolled_back": args.rolled_back,
        "note": args.note, "date": args.date})


def unit_values(folder, session, key):
    path = folder / f"session-{session['n']:02d}-{session['mode']}.json"
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    values = []
    rows = ((data.get("plain_units") or []) if session["mode"] == "chat" else (data.get("units") or []))
    for u in rows:
        v = u.get(key)
        if v is None:
            v = (u.get("metrics") or {}).get(key)
        if isinstance(v, (int, float)):
            values.append(v)
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("append", "table"))
    parser.add_argument("folders", nargs="*", type=Path)
    parser.add_argument("--id")
    parser.add_argument("--phase", default="0")
    parser.add_argument("--variable", default="")
    parser.add_argument("--base", default=None)
    parser.add_argument("--command", default=None)
    parser.add_argument("--quality", default="NOT_TESTED")
    parser.add_argument("--conclusion", default="NOT_TESTED")
    parser.add_argument("--adopted", default="false")
    parser.add_argument("--rolled-back", default="false")
    parser.add_argument("--note", default=None)
    parser.add_argument("--date", default=None)
    args = parser.parse_args()
    if args.action == "append":
        if not args.folders:
            raise SystemExit("give run folders")
        import time
        args.date = args.date or time.strftime("%Y-%m-%d")
        with LEDGER.open("a", encoding="utf-8") as f:
            for folder in args.folders:
                rec = record(folder, args)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(json.dumps({"id": rec["id"], "by_mode": rec["runs"]["by_mode"], "stage_completed": rec["stage_completed"]}, ensure_ascii=False))
        return
    rows = [json.loads(l) for l in LEDGER.read_text(encoding="utf-8").splitlines() if l.strip()] if LEDGER.is_file() else []
    print("| id | phase | variable | exe | mode | sessions | units | commit P50/P95 ms | start P50 | generate P50 | first signal P50 | tools | adopted | conclusion |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        modes = r.get("runs", {}).get("by_mode") or {}
        if not modes:
            print(f"| {r['id']} | {r['phase']} | {r['variable']} | {r['exe_sha256'][:8]} | - | 0 | - | - | - | - | - | - | {r['adopted']} | {r['conclusion']} |")
        for mode, m in modes.items():
            c = m["unit_commit_ms"]
            print(f"| {r['id']} | {r['phase']} | {r['variable']} | {r['exe_sha256'][:8]} | {mode} | {m['sessions']} | {m['units']} | "
                  f"{c.get('p50', '-')}/{c.get('p95', '-')} | {m['unit_start_ms'].get('p50', '-')} | {m['generate_ms'].get('p50', '-')} | "
                  f"{(m['first_signal_ms'] or {}).get('p50', '-')} | {m['tools']}/{m['valid_acked']} | {r['adopted']} | {r['conclusion']} |")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
