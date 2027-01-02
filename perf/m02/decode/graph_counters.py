"""Read the ggml-cuda graph outcome counters a metrics-v2 + graph-stats engine prints after every
FC unit and turn the cumulative counters into per-unit deltas.

    python perf/m02/decode/graph_counters.py <run-folder> [...] [--json out.json]

The line (one per FC unit, after the non-spoken decode) is
    [prof] graph capture=N replay=N eager=N warmup=N disabled=N incompat_split=N incompat_mmulid=N
The counters are process-wide: every ggml-cuda graph_compute call of the process counts, so a
unit's delta covers the LLM decode steps, the Talker, the vocoder flow and the vision / whisper
encoders together. The script prints the per-unit deltas, the totals, and the ratio of eager calls
to graph calls so a run can say whether the default path ever replayed a graph on this device.
"""
import argparse
import json
import re
import sys
from pathlib import Path

KEYS = ("capture", "replay", "eager", "warmup", "disabled", "incompat_split", "incompat_mmulid")
GRAPH = re.compile(r"\[prof\] graph " + " ".join(k + r"=(\d+)" for k in KEYS))
SPOKEN = re.compile(r"\[prof\] llm decode \(fc spoken\) n_past=\d+->\d+ tokens=(\d+) ms=([\d.]+)")
NS = re.compile(r"\[prof\] llm decode \(fc non-spoken\) n_past=\d+->\d+ tokens=\d+ ms=([\d.]+) steps=(\d+)")
TTS = re.compile(r"\[prof\] tts unit=\d+ n_text=\d+ cond=\d+ n_audio=(\d+) talker_ms=([\d.]+)")


def dist(values):
    v = sorted(x for x in values if x is not None)
    if not v:
        return {"n": 0}
    q = lambda p: v[min(len(v) - 1, int((len(v) - 1) * p + 0.5))]
    return {"n": len(v), "mean": round(sum(v) / len(v), 1), "p50": round(q(0.5), 1), "p95": round(q(0.95), 1), "min": v[0], "max": v[-1], "sum": sum(v)}


def analyse(folder):
    lines = (folder / "server.log").read_text(encoding="utf-8", errors="replace").splitlines()
    prev = {k: 0 for k in KEYS}
    units, spoken_tokens, ns_steps, tts_tokens = [], 0, 0, 0
    pending = {"spoken_tokens": 0, "ns_steps": 0, "tts_tokens": 0, "spoken_ms": 0.0, "ns_ms": 0.0, "tts_ms": 0.0}
    for line in lines:
        m = SPOKEN.search(line)
        if m:
            pending["spoken_tokens"] += int(m.group(1)); pending["spoken_ms"] += float(m.group(2)); continue
        m = NS.search(line)
        if m:
            pending["ns_steps"] += int(m.group(2)); pending["ns_ms"] += float(m.group(1)); continue
        m = TTS.search(line)
        if m:
            pending["tts_tokens"] += int(m.group(1)); pending["tts_ms"] += float(m.group(2)); continue
        m = GRAPH.search(line)
        if not m:
            continue
        cur = {k: int(m.group(i + 1)) for i, k in enumerate(KEYS)}
        d = {k: cur[k] - prev[k] for k in KEYS}
        prev = cur
        steps = pending["spoken_tokens"] + pending["ns_steps"] + pending["tts_tokens"]
        d.update(pending)
        d["decode_steps"] = steps
        d["graph_calls"] = d["capture"] + d["replay"] + d["eager"] + d["warmup"] + d["disabled"]
        d["graph_calls_per_step"] = round(d["graph_calls"] / steps, 2) if steps else None
        d["replay_share"] = round(d["replay"] / d["graph_calls"], 3) if d["graph_calls"] else None
        units.append(d)
        pending = {"spoken_tokens": 0, "ns_steps": 0, "tts_tokens": 0, "spoken_ms": 0.0, "ns_ms": 0.0, "tts_ms": 0.0}
        spoken_tokens += d["spoken_tokens"]; ns_steps += d["ns_steps"]; tts_tokens += d["tts_tokens"]
    if not units:
        return {"run": folder.name, "error": "no [prof] graph lines (engine without graph-stats.patch?)"}
    total = {k: sum(u[k] for u in units) for k in KEYS}
    calls = sum(u["graph_calls"] for u in units)
    steps = spoken_tokens + ns_steps + tts_tokens
    return {"run": folder.name, "units": len(units), "totals": total, "graph_calls": calls,
            "decode_steps": {"spoken_tokens": spoken_tokens, "non_spoken_steps": ns_steps, "tts_audio_tokens": tts_tokens, "all": steps},
            "graph_calls_per_decode_step": round(calls / steps, 2) if steps else None,
            "replay_share": round(total["replay"] / calls, 3) if calls else None,
            "capture_share": round(total["capture"] / calls, 3) if calls else None,
            "eager_share": round(total["eager"] / calls, 3) if calls else None,
            "warmup_share": round(total["warmup"] / calls, 3) if calls else None,
            "disabled_share": round(total["disabled"] / calls, 3) if calls else None,
            "per_unit": {k: dist([u[k] for u in units]) for k in ("graph_calls", "capture", "replay", "eager", "warmup", "disabled", "decode_steps", "graph_calls_per_step")},
            "units_detail": units}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    reports = [analyse(f) for f in args.folders]
    for r in reports:
        if "error" in r:
            print(r["run"], "ERROR", r["error"]); continue
        print(f"\n== {r['run']}: {r['units']} units, {r['graph_calls']} graph_compute calls over {r['decode_steps']['all']} decode steps "
              f"(spoken {r['decode_steps']['spoken_tokens']} + non-spoken {r['decode_steps']['non_spoken_steps']} + talker {r['decode_steps']['tts_audio_tokens']})")
        print(f"   per decode step: {r['graph_calls_per_decode_step']} graph_compute calls")
        print(f"   outcomes: replay {r['replay_share']:.1%}  capture {r['capture_share']:.1%}  eager {r['eager_share']:.1%}  warmup {r['warmup_share']:.1%}  disabled {r['disabled_share']:.1%}"
              f"   incompatible: split {r['totals']['incompat_split']}  mul_mat_id {r['totals']['incompat_mmulid']}")
        p = r["per_unit"]
        print(f"   per unit: calls mean {p['graph_calls']['mean']} p50 {p['graph_calls']['p50']} p95 {p['graph_calls']['p95']}; "
              f"replay mean {p['replay']['mean']}  capture mean {p['capture']['mean']}  eager mean {p['eager']['mean']}  warmup mean {p['warmup']['mean']}  disabled mean {p['disabled']['mean']}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(reports, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
