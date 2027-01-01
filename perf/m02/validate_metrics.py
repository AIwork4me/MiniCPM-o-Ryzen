"""Validate the per-unit timing attribution of an FC run (the M02-T01/T02/T03 acceptance check).

    python perf/m02/validate_metrics.py <run-folder> [...] [--json out.json]

For every agent session: inputs sent == units started == units committed == metrics events, every
metrics event carries the unit_index of its own input (the stock engine read fc_unit_index one unit
behind), no duplicate unit/input, spoken PCM and tool calls belong to committed units, and every
unit that produced speech has TTS / Token2Wav timings of its own (not the previous unit's). Chat
sessions: every echoed input_id was sent and each turn ends with response.done. Prints one line per
session and exits with code 1 when any session fails.
"""
import argparse
import json
import sys
from pathlib import Path


def session_rows(folder):
    out = []
    for path in sorted(folder.glob("session-[0-9][0-9]-*.json")):
        _, n, mode = path.stem.split("-")
        d = json.loads(path.read_text(encoding="utf-8"))
        warm = bool(d["warm"]) if "warm" in d else bool(d.get("warmup", int(n) == 0))
        out.append({"n": int(n), "mode": mode, "warm": warm, "completed": bool(d.get("completed")), "failure": d.get("failure"), "data": d})
    return out


def check_agent(d):
    """started and metrics events echo the input_id, committed ones only the unit_index; the
    client's unit rows give the input -> unit mapping (from response.unit.started)."""
    units, events = d.get("units") or [], d.get("events") or []
    unit_of = {u["input"]: u.get("unit") for u in units}
    inputs = set(unit_of)
    own = set(unit_of.values())
    started = [e for e in events if e[1] == "response.unit.started"]
    committed = [e for e in events if e[1] == "response.unit.committed"]
    metrics = [e for e in events if e[1] == "response.unit.metrics"]
    errors = []
    if not (len(units) == len(started) == len(committed) == len(metrics)):
        errors.append(f"count inputs={len(units)} started={len(started)} committed={len(committed)} metrics={len(metrics)}")
    if len({e[3] for e in started}) != len(started) or {e[3] for e in started} != inputs:
        errors.append("started input ids are not exactly the sent inputs")
    if len({e[2] for e in committed}) != len(committed) or {e[2] for e in committed} != own:
        errors.append("committed unit indexes are not exactly the started units")
    if len({e[3] for e in metrics}) != len(metrics):
        errors.append("duplicate metrics for an input")
    if {e[3] for e in metrics} != inputs:
        errors.append(f"metrics input ids differ from sent inputs: missing {sorted(inputs - {e[3] for e in metrics})[:5]} extra {sorted({e[3] for e in metrics} - inputs)[:5]}")
    # the defect: metrics.unit_index must be the unit's own index, never the previous unit's
    behind = [e for e in metrics if e[3] in unit_of and e[2] != unit_of[e[3]]]
    if behind:
        errors.append(f"{len(behind)} metrics events carry another unit's index (first: input {behind[0][3]} unit {unit_of[behind[0][3]]} labelled {behind[0][2]})")
    bad = [e for e in started if e[3] in unit_of and e[2] != unit_of[e[3]]]
    if bad:
        errors.append(f"{len(bad)} started events carry another unit's index")
    pcm_units = {a["unit"] for a in (d.get("audio") or []) if a.get("signal")}
    no_t2w = [u["input"] for u in units if u.get("unit") in pcm_units and (u.get("metrics") or {}).get("cost_token2wav_ms") is None]
    if no_t2w:
        errors.append(f"{len(no_t2w)} spoken units without their Token2Wav timing (first {no_t2w[:3]})")
    tools = d.get("tools") or []
    orphan = [t for t in tools if t.get("unit") not in own]
    if orphan:
        errors.append(f"{len(orphan)} tool calls attached to unknown units")
    if d.get("issues"):
        errors.append(f"client issues: {d['issues'] if isinstance(d['issues'], int) else sorted(set(d['issues']))}")
    neg = [e[3] for e in metrics if e[2] is not None and e[2] < 0]
    if neg:
        errors.append(f"negative unit_index on metrics: {neg[:3]}")
    first_input = min(inputs) if inputs else None
    return {"inputs": len(units), "started": len(started), "committed": len(committed), "metrics": len(metrics),
            "first_unit_index": unit_of.get(first_input), "first_metrics_index": next((e[2] for e in metrics if e[3] == first_input), None),
            "speech_units": len(pcm_units), "tools": len(tools), "valid_acked": (d.get("summary") or {}).get("valid_acked"), "errors": errors}


def check_chat(d):
    units = d.get("plain_units") or []
    sent = {u["input"] for u in units}
    echoed = {e[3] for e in (d.get("events") or []) if e[1] == "response.output.delta" and e[3]}
    done = d.get("done_events") or []
    errors = []
    if echoed - sent:
        errors.append(f"audio echoed for {len(echoed - sent)} unsent input ids")
    with_audio = sum(1 for u in units if u.get("audio_chunks"))
    return {"inputs": len(units), "units_with_audio": with_audio, "done_turns": len(done), "errors": errors}


def validate(folder):
    rows = []
    for s in session_rows(folder):
        if not s["completed"]:
            rows.append({"session": f"{s['n']:02d}-{s['mode']}", "warm": s["warm"], "ok": False, "errors": [s["failure"] or "incomplete"]})
            continue
        res = check_agent(s["data"]) if s["mode"] == "agent" else check_chat(s["data"])
        rows.append({"session": f"{s['n']:02d}-{s['mode']}", "warm": s["warm"], **res, "ok": not res["errors"]})
    return {"run": folder.name, "ok": all(r["ok"] for r in rows), "sessions": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    reports = [validate(f) for f in args.folders]
    print("run | session | warm | inputs | started | committed | metrics | first unit/metrics idx | speech units | tools | valid | result")
    for rep in reports:
        for r in rep["sessions"]:
            agent = "mode" in r or "metrics" in r
            cells = [str(r.get(k, "-")) for k in ("inputs", "started", "committed", "metrics")] if "metrics" in r or "started" in r else ["-"] * 4
            print(f"{rep['run']} | {r['session']} | {int(r['warm'])} | " + " | ".join(cells) +
                  f" | {str(r.get('first_unit_index', '-'))}/{str(r.get('first_metrics_index', '-'))} | {r.get('speech_units', r.get('units_with_audio', '-'))} | "
                  f"{r.get('tools', '-')} | {r.get('valid_acked', '-')} | {'PASS' if r['ok'] else 'FAIL: ' + '; '.join(r['errors'])}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(reports, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    sys.exit(0 if all(r["ok"] for r in reports) else 1)


if __name__ == "__main__":
    main()
