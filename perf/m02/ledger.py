"""Append experiment records to the M02 ledger from one or more run_bench.py run folders.

    python perf/m02/ledger.py append <run-folder> [--id B0-002] [--phase 0] [--variable "fc=true, B0-fixed"]
        [--conclusion "..."] [--adopted false] [--note "..."]
    python perf/m02/ledger.py table            # summarize the ledger as a markdown table
    python perf/m02/ledger.py summary [--prefix B0]   # cross-checkable session / tool / receipt counts
    python perf/m02/ledger.py regenerate      # rebuild every record from its raw run folder, keep annotations

The record keeps identities (repo/engine commits, exe, model, input, runtime) and the per-session
summaries, never raw logs. Paths under the home directory are scrubbed.

Percentiles: linear interpolation (numpy default, R type 7; the Mac reference definition) is the
formal one. `regenerate` keeps, for every record that existed before the switch, the old
nearest-rank numbers under "legacy" so published figures stay reproducible; it also recomputes the
records written before unit_values() learned to read the metrics block (B0-002-agent showed
generate_ms / wall_clock_ms with n=0 although 54 samples exist). The previous ledger is copied to
experiments.v1.jsonl once and never touched again.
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


def _analyze():
    import importlib.util
    spec = importlib.util.spec_from_file_location("analyze_latency", ROOT / "perf" / "m02" / "analyze_latency.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


analyze = _analyze()
dist = lambda values, method=analyze.QUANTILE: analyze.dist(values, method)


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
            "sent": summ.get("sent"), "committed": summ.get("committed"), "metrics_events": summ.get("metrics"), "tools": summ.get("tool_calls"),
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
        def pooled(key, method=analyze.QUANTILE):
            return dist([v for s in rows for v in unit_values(folder, s, key)], method)
        by_mode[mode] = {"sessions": len(rows), "units": sum(s["committed"] or 0 for s in rows), "quantile": analyze.QUANTILE,
                         "unit_commit_ms": pooled("commit_ms"), "unit_start_ms": pooled("start_ms"), "generate_ms": pooled("generate_ms"),
                         "wall_clock_ms": pooled("wall_clock_ms"), "first_signal_ms": pooled("signal_ms"), "valid_acked": sum(s["valid_acked"] or 0 for s in rows),
                         "tools": sum(s["tools"] or 0 for s in rows), "done_events": sum(s["done_events"] for s in rows),
                         "metrics_events": sum(s.get("metrics_events") or 0 for s in rows), "issues": sum(s.get("issues") or 0 for s in rows)}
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


def summary(prefix=""):
    """Cross-checkable counts per experiment: every session category, tool calls, valid receipts."""
    rows = read()
    cats = ("all", "warm", "formal", "failed", "switch", "stability")
    out = {"experiments": [], "total": {c: 0 for c in cats}, "tool_calls": 0, "valid_acked": 0}
    for r in rows:
        if prefix and not r["id"].startswith(prefix):
            continue
        ss = r.get("runs", {}).get("sessions") or []
        kind = "switch" if "switch" in r["id"] else ("stability" if any(k in r["id"] for k in ("validate", "stability", "long", "reconnect")) else "formal")
        row = {"id": r["id"], "kind": kind, "all": len(ss), "warm": sum(1 for x in ss if x.get("warm")), "formal": 0, "switch": 0, "stability": 0,
               "failed": sum(1 for x in ss if not x.get("completed")), "sessions_in_ledger": len(ss),
               "tool_calls": sum(x.get("tools") or 0 for x in ss), "valid_acked": sum(x.get("valid_acked") or 0 for x in ss),
               "units_sent": sum(x.get("sent") or 0 for x in ss), "units_committed": sum(x.get("committed") or 0 for x in ss),
               "metrics_events": sum(x.get("metrics_events") or 0 for x in ss), "issues": sum(x.get("issues") or 0 for x in ss)}
        row[kind] = row["all"] - row["warm"] - row["failed"]  # measured sessions of this kind
        out["experiments"].append(row)
        for c in cats:
            out["total"][c] += row.get(c, 0) if c != "all" else row["all"]
        out["tool_calls"] += row["tool_calls"]
        out["valid_acked"] += row["valid_acked"]
    return out


def regenerate(reason):
    """Rebuild every record from its raw run folder with the current code; annotations (variable,
    conclusion, adopted, note, ...) come from the existing record. Keeps the previous file as
    experiments.v1.jsonl and stores the old numbers of each record under "legacy"."""
    import shutil
    import time
    old = read()
    if not old:
        raise SystemExit("ledger is empty")
    backup = LEDGER.with_name("experiments.v1.jsonl")
    if not backup.is_file():
        shutil.copy2(LEDGER, backup)
    changes, fresh = [], []
    with LEDGER.open("w", encoding="utf-8") as f:
        for prev in old:
            folder = Path(str(prev["raw_path"]).replace("<root>", str(ROOT)))
            if not (folder / "result.json").is_file():
                raise SystemExit(f"raw run folder missing for {prev['id']}: {folder}")
            ns = argparse.Namespace(**{k: prev.get(k) for k in ("id", "phase", "variable", "base", "command", "quality", "conclusion", "adopted", "rolled_back", "note", "date")})
            ns.base = prev.get("base_experiment")
            rec = record(folder, ns)
            rec["legacy"] = {"quantile": analyze.LEGACY_QUANTILE, "by_mode": prev.get("runs", {}).get("by_mode"), "regenerated_from": "experiments.v1.jsonl"}
            rec["regenerated"] = {"date": time.strftime("%Y-%m-%d"), "reason": reason}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            for mode, m in rec["runs"]["by_mode"].items():
                was = ((prev.get("runs", {}).get("by_mode") or {}).get(mode) or {})
                for key in ("generate_ms", "wall_clock_ms", "unit_commit_ms", "unit_start_ms"):
                    a, b = (was.get(key) or {}).get("n"), m[key].get("n")
                    if a != b:
                        changes.append(f"{rec['id']} {mode} {key}: n {a} -> {b}, p50 {(was.get(key) or {}).get('p50')} -> {m[key].get('p50')} (linear)")
            fresh.append(rec["id"])
    return {"regenerated": fresh, "changes": changes, "backup": backup.name}


def read():
    return [json.loads(l) for l in LEDGER.read_text(encoding="utf-8").splitlines() if l.strip()] if LEDGER.is_file() else []


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("append", "table", "summary", "regenerate"))
    parser.add_argument("--prefix", default="", help="summary: only experiments whose id starts with this")
    parser.add_argument("--reason", default="recomputed with linear quantiles; metrics block read for every unit")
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
    if args.action == "summary":
        s = summary(args.prefix)
        print("| id | kind | all | warm | formal | failed | units sent/committed | metrics events | issues | tool calls | valid receipts |")
        print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for e in s["experiments"]:
            print(f"| {e['id']} | {e['kind']} | {e['all']} | {e['warm']} | {e['formal']} | {e['failed']} | {e['units_sent']}/{e['units_committed']} | "
                  f"{e['metrics_events']} | {e['issues']} | {e['tool_calls']} | {e['valid_acked']} |")
        t = s["total"]
        print(f"| **total** | | {t['all']} | {t['warm']} | {t['formal']} | {t['failed']} | | | | {s['tool_calls']} | {s['valid_acked']} |")
        return
    if args.action == "regenerate":
        print(json.dumps(regenerate(args.reason), ensure_ascii=False, indent=1))
        return
    rows = read()
    print("| id | phase | variable | exe | mode | sessions | units | metrics | commit P50/P95 ms | start P50 | generate P50 (n) | first signal P50 | tools | adopted | conclusion |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        modes = r.get("runs", {}).get("by_mode") or {}
        if not modes:
            print(f"| {r['id']} | {r['phase']} | {r['variable']} | {r['exe_sha256'][:8]} | - | 0 | - | - | - | - | - | - | {r['adopted']} | {r['conclusion']} |")
        for mode, m in modes.items():
            c = m["unit_commit_ms"]
            print(f"| {r['id']} | {r['phase']} | {r['variable']} | {r['exe_sha256'][:8]} | {mode} | {m['sessions']} | {m['units']} | {m.get('metrics_events', '-')} | "
                  f"{c.get('p50', '-')}/{c.get('p95', '-')} | {m['unit_start_ms'].get('p50', '-')} | {m['generate_ms'].get('p50', '-')} (n={m['generate_ms'].get('n', 0)}) | "
                  f"{(m['first_signal_ms'] or {}).get('p50', '-')} | {m['tools']}/{m['valid_acked']} | {r['adopted']} | {r['conclusion']} |")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
