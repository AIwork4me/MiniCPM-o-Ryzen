"""Per-unit engine timings from a run folder's server.log ([prof] lines) and result.json.
CPU-side [prof] numbers are only comparable between runs; the prefill value is the async
submit time, not GPU time. Usage: python perf/e000/prof_summary.py <run dir> [<run dir> ...]"""
import json
import re
import statistics
import sys
from pathlib import Path

PATTERNS = {
    "vpm_ms": r"\[prof\] encoder index=\d+ VPM=([\d.]+)ms",
    "apm_ms": r"\[prof\] encoder index=\d+ VPM=[\d.]+ms APM=([\d.]+)ms",
    "prefill_ms": r"\[prof\] llm prefill \(fused\).*? ms=([\d.]+)",
    "spoken_ms": r"\[prof\] llm decode \(fc spoken\).*? ms=([\d.]+)",
    "nonspoken_ms": r"\[prof\] llm decode \(fc non-spoken\).*? ms=([\d.]+)",
    "nonspoken_steps": r"\[prof\] llm decode \(fc non-spoken\).*? steps=(\d+)",
    "tts_ms": r"\[prof\] tts unit=\d+ .*? talker_ms=([\d.]+)",
    "t2w_ms": r"\[prof\] t2w tok_in=\d+ audio=[\d.]+s t2w_ms=([\d.]+)",
}
MARKS = {"init_start": "=== omni_init start", "init_done": "=== omni_init success", "prefill_done": "O5 FC: system prefill done"}


def stamp(line):
    m = re.match(r"(\d\d):(\d\d):(\d\d)\.(\d\d\d) ", line)
    return int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]) + int(m[4]) / 1000 if m else None


def summary(folder):
    text = (folder / "server.log").read_text(encoding="utf-8", errors="replace")
    out = {"label": folder.name.split("-", 1)[-1]}
    for key, pattern in PATTERNS.items():
        values = [float(v) for v in re.findall(pattern, text)]
        if values:
            out[key] = {"n": len(values), "median": round(statistics.median(values), 1), "max": round(max(values), 1)}
    marks = {}
    for line in text.splitlines():
        for key, needle in MARKS.items():
            if key not in marks and needle in line and stamp(line) is not None:
                marks[key] = stamp(line)
    if len(marks) == 3:
        out["cold"] = {"init_s": round(marks["init_done"] - marks["init_start"], 1),
                       "sysprefill_s": round(marks["prefill_done"] - marks["init_done"], 1)}
    result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    events = {e["event"]: e["ms"] for e in result.get("events") or [] if "event" in e}
    if "received.session.created" in events:
        out["session_created_s"] = round(events["received.session.created"] / 1000, 1)
    out["completed"] = result.get("stage_completed")
    return out


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        print(json.dumps(summary(Path(arg)), ensure_ascii=False))
