"""Collect E000 run folders into sanitized evidence: one JSON file plus a markdown table.
Only identity/result fields written by run_e000.py are read; server.log, inputs and client
logs stay local. Usage: python perf/e000/collect.py <evidence.json> <run dir> [<run dir> ...]"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import perf_ryzen as perf


def replay_summary(folder):
    """fc-bench counts and P50/P95 for the key latency metrics; nothing from the media."""
    if not (folder / "summary.json").is_file():
        return None
    rows = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    out = []
    for row in rows:
        keep = {k: row.get(k) for k in ("index", "warmup", "completed", "failure", "expected", "sent", "committed", "metrics",
                                        "audio_chunks", "signal_chunks", "tool_calls", "valid_acked", "issues", "over_1s")}
        for k in ("commit_ms", "start_ms", "pcm_ms", "signal_ms", "generate_ms", "tool_ack_ms", "cost_token2wav_ms"):
            keep[k] = {x: (row.get(k) or {}).get(x) for x in ("n", "p50", "p95")}
        out.append(keep)
    return out


def wav_stats(folder):
    """sniff runs: per-unit TTS audio length and RMS from events.ndjson (local file)."""
    if not (folder / "events.ndjson").is_file():
        return None
    return [{k: e.get(k) for k in ("unit", "sample_rate", "seconds", "rms")} for e in
            (json.loads(l) for l in (folder / "events.ndjson").read_text(encoding="utf-8", errors="replace").splitlines())
            if e.get("event") == "client.wav"]


def load(folder):
    identity = json.loads((folder / "identity.json").read_text(encoding="utf-8"))
    result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    crash = result.get("crash") or {}
    return {
        "debug": identity.get("debug", False), "replay": replay_summary(folder), "tts_audio": wav_stats(folder),
        "label": result["label"], "stage": result["stage"], "runtime": identity["runtime"]["mode"],
        "exe_sha256": identity["exe_sha256"][:16], "src_head": identity["src"]["head"][:12],
        "src_numstat_sha256": identity["src"]["numstat_sha256"][:16], "toggles": identity["toggles"],
        "port": identity["port"], "listener_matches_pid": result.get("listener_pids") and len(result["listener_pids"]) == 1,
        "health_s": result.get("health_s"), "client_s": result.get("client_s"), "client_exit": result.get("client_exit"),
        "completed": result.get("stage_completed", False), "exit_hex": result.get("exit_hex"),
        "last_event": (result.get("events") or [{}])[-1], "event_count": len(result.get("events") or []),
        "crash": ({"code": crash["code"], "access": crash["access"], "at": f"{crash['module']}+{crash['rva']}",
                   "symbol": crash.get("symbol"), "thread": crash["thread"], "thread_name": crash.get("thread_name"),
                   "frames": [f"{f['module']}+{f['rva']}" + (f" {f['symbol']}" if f.get("symbol") else "") for f in crash["frames"][:14]]}
                  if crash else None),
        "first_chance": result.get("first_chance"),
        "modules": {m["name"]: {"category": m["category"], "version": m["version"], "sha256": m["sha256"][:16]}
                   for m in (result.get("phases", {}).get("health") or result.get("phases", {}).get("exit") or {}).get("modules", [])},
    }


def table(rows):
    out = ["| label | runtime | stage | toggles | result | exit | HIP runtime loaded |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        mods = r["modules"]
        hip = f"amdhip64_7 {mods.get('amdhip64_7.dll', {}).get('version', '?')} [{mods.get('amdhip64_7.dll', {}).get('category', '?')}]"
        if "amd_comgr.dll" in mods or "amd_comgr_3.dll" in mods:
            name = "amd_comgr.dll" if "amd_comgr.dll" in mods else "amd_comgr_3.dll"
            hip += f", {name} [{mods[name]['category']}]"
        if "rocm_kpack.dll" in mods:
            hip += ", rocm_kpack [appdir]"
        hip += f", rocblas {mods.get('rocblas.dll', {}).get('version', '?')} [{mods.get('rocblas.dll', {}).get('category', '?')}]"
        toggles = ", ".join(f"{k}={v}" for k, v in r["toggles"].items()) or "-"
        verdict = "PASS" if r["completed"] else (f"CRASH {r['crash']['code']} at {r['crash']['at']}" if r["crash"] else "FAIL")
        out.append(f"| {r['label']} | {r['runtime']} | {r['stage']} | {toggles} | {verdict} | {r['exit_hex'] or r.get('client_exit')} | {hip} |")
    return "\n".join(out)


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    rows = [load(Path(p)) for p in sys.argv[2:]]
    perf.write(dest, {"note": "Sanitized E000 cold-start trials. Times in seconds; paths and dumps stay local.",
                      "runs": rows})
    print(table(rows))
