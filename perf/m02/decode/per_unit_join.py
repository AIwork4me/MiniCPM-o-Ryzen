"""Join the engine's [prof] stage lines to the client's per-unit rows, one row per unit, for one run.

    python perf/m02/decode/per_unit_join.py <run-folder> [...] [--json out.json] [--sessions 1,2,3]

The server.log carries one encoder / fused-prefill / spoken-decode / non-spoken-decode line per
unit in submission order, one Talker line per spoken-path unit (with the unit index), and the
vocoder lines between two Talker lines belong to the earlier unit. The client's session file
carries the same units in input order with send / start / commit times, the engine's metrics
event and the tool calls. Joining them gives the per-unit table M02.2 section 4.1 asks for:
where the time of one second of input goes, per unit, with the slowest units named.

Stage times are host times measured by the thread that ran the stage: the fused prefill figure is
the enqueue time (the GPU drains it inside the first spoken decode step), the spoken and non-spoken
figures include the GPU drain and any vocoder / Talker work that shared the GPU meanwhile. The
critical path below is the sequential LLM pipeline (encoder || audio, prefill, spoken, non-spoken)
that gates the commit; Talker and vocoder run on other threads and are reported beside it.
"""
import argparse
import json
import re
import sys
from pathlib import Path

PROF = re.compile(r"^(\S+) \[prof\] (.*)$")
ENC = re.compile(r"encoder index=(\d+) VPM=([\d.]+)ms APM=([\d.]+)ms wall=([\d.]+)ms")
PF = re.compile(r"llm prefill \(fused\) n_past=(\d+)->(\d+) pos=\+(\d+) tokens=(\d+) ms=([\d.]+)")
SP = re.compile(r"llm decode \(fc spoken\) n_past=(\d+)->(\d+) tokens=(\d+) ms=([\d.]+)")
NS = re.compile(r"llm decode \(fc non-spoken\) n_past=(\d+)->(\d+) tokens=(\d+) ms=([\d.]+) steps=(\d+)")
TTS = re.compile(r"tts unit=(\d+) n_text=(\d+) cond=(\d+) n_audio=(\d+) talker_ms=([\d.]+)")
T2W = re.compile(r"t2w tok_in=(\d+) audio=([\d.]+)s t2w_ms=([\d.]+)")
SESSION_START = re.compile(r"O5 FC session: .*tools")


def clock(text):
    """HH:MM:SS.mmm or H.M.S.mmm (the log's other timestamp form) -> seconds."""
    parts = text.split(":") if ":" in text else text.split(".")
    try:
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
        if len(parts) == 4:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2]) + int(parts[3]) / 1000
    except ValueError:
        pass
    return None


def parse_prof(path):
    """Every [prof] line with its session ordinal (0 = warm-up), in order."""
    out, session = [], -1
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if SESSION_START.search(line):
            session += 1
            continue
        m = PROF.match(line)
        if not m:
            continue
        t, body = clock(m.group(1)), m.group(2)
        for kind, rx in (("enc", ENC), ("pf", PF), ("sp", SP), ("ns", NS), ("tts", TTS), ("t2w", T2W)):
            g = rx.search(body)
            if g:
                out.append({"session": session, "t": t, "kind": kind, "g": [float(x) if "." in x else int(x) for x in g.groups()]})
                break
    return out


def quantile(values, q):
    if not values:
        return None
    s = sorted(values)
    pos = (len(s) - 1) * q
    lo = int(pos)
    return round(s[lo] + (s[min(lo + 1, len(s) - 1)] - s[lo]) * (pos - lo), 2)


def dist(values):
    v = [x for x in values if x is not None]
    return {"n": len(v), "mean": round(sum(v) / len(v), 1) if v else None, "p50": quantile(v, 0.5), "p95": quantile(v, 0.95),
            "min": min(v) if v else None, "max": max(v) if v else None, "sum": round(sum(v), 1) if v else None}


def join_session(units, prof, session):
    """units: the client's rows for one session (input order); prof: this session's lines in order."""
    by_kind = {k: [p for p in prof if p["kind"] == k] for k in ("enc", "pf", "sp", "ns", "tts", "t2w")}
    if not all(len(by_kind[k]) == len(units) for k in ("enc", "pf", "sp", "ns")):
        return None, f"line counts enc={len(by_kind['enc'])} pf={len(by_kind['pf'])} sp={len(by_kind['sp'])} ns={len(by_kind['ns'])} vs units={len(units)}"
    # vocoder time per unit: every t2w line after a Talker line belongs to that unit until the next Talker line
    t2w_by_unit, t2w_events_by_unit, current = {}, {}, None
    for p in prof:
        if p["kind"] == "tts":
            current = int(p["g"][0])
            t2w_by_unit.setdefault(current, 0.0)
            t2w_events_by_unit.setdefault(current, 0)
        elif p["kind"] == "t2w" and current is not None:
            t2w_by_unit[current] += p["g"][2]
            t2w_events_by_unit[current] += 1
    tts_by_unit = {int(p["g"][0]): p for p in by_kind["tts"]}
    rows = []
    for k, u in enumerate(units):
        m = u.get("metrics") or {}
        enc, pf, sp, ns = by_kind["enc"][k], by_kind["pf"][k], by_kind["sp"][k], by_kind["ns"][k]
        ui = u.get("unit")
        tts = tts_by_unit.get(ui)
        row = {"input": u["input"], "unit": ui, "kv_before": pf["g"][0], "kv_after": ns["g"][1], "kv_len": m.get("kv_cache_length"),
               "vpm_ms": enc["g"][1], "apm_ms": enc["g"][2], "enc_wall_ms": enc["g"][3],
               "prefill_tokens": pf["g"][3], "prefill_submit_ms": pf["g"][4],
               "spoken_tokens": sp["g"][2], "spoken_ms": sp["g"][3],
               "non_spoken_steps": ns["g"][4], "non_spoken_ms": ns["g"][3],
               "tts_ms": tts["g"][4] if tts else None, "tts_audio_tokens": tts["g"][3] if tts else None,
               "t2w_ms": round(t2w_by_unit.get(ui, 0.0), 1) if ui in t2w_by_unit else None, "t2w_events": t2w_events_by_unit.get(ui),
               "tools": 0,
               "send_ms": u.get("send_ms"), "start_ms": u.get("start_ms"), "commit_ms": u.get("commit_ms"),
               "signal_ms": u.get("signal_ms"), "generate_ms": m.get("generate_ms"), "wall_clock_ms": m.get("wall_clock_ms"),
               "queue_wait_ms": m.get("queue_wait_ms"), "cost_token2wav_ms": m.get("cost_token2wav_ms")}
        # the sequential LLM pipeline that gates this unit's commit
        row["pipeline_ms"] = round(enc["g"][3] + pf["g"][4] + sp["g"][3] + ns["g"][3], 1)
        # what the handler waited for after the prefill call returned: both decodes plus their submit gaps
        row["generate_residual_ms"] = round(m["generate_ms"] - sp["g"][3] - ns["g"][3], 1) if m.get("generate_ms") is not None else None
        # client-side queue: how long after its scheduled send the engine started this unit
        if u.get("send_ms") is not None and u.get("start_ms") is not None:
            row["client_wait_ms"] = round(u["start_ms"], 1)
        rows.append(row)
    # tools: the client attaches tool calls to units
    return rows, None


def join(folder, tools_by_session=None):
    """Prefer the stage fields the metrics-v2 engine writes into every unit's metrics event; fall
    back to joining the server.log [prof] lines for engines without them."""
    prof = parse_prof(folder / "server.log")
    rows, notes = [], []
    staged = 0
    for n in range(8):
        path = folder / f"session-{n:02d}-agent.json"
        if not path.is_file():
            continue
        d = json.loads(path.read_text(encoding="utf-8"))
        if not d.get("completed") or d.get("warm"):
            continue
        units = d.get("units") or []
        if units and (units[0].get("metrics") or {}).get("spoken_ms") is not None:
            staged += 1
            tool_units = {}
            for t in d.get("tools") or []:
                tool_units[t.get("unit")] = tool_units.get(t.get("unit"), 0) + 1
            for u in units:
                m = u.get("metrics") or {}
                row = {"input": u["input"], "unit": u.get("unit"), "kv_len": m.get("kv_cache_length"),
                       "vpm_ms": m.get("vpm_ms"), "apm_ms": m.get("apm_ms"), "enc_wall_ms": m.get("enc_wall_ms"),
                       "prefill_tokens": None, "prefill_submit_ms": m.get("prefill_ms") if m.get("prefill_ms") is not None else m.get("prefill_submit_ms"),
                       "spoken_tokens": m.get("n_tokens"), "spoken_ms": m.get("spoken_ms"),
                       "non_spoken_steps": m.get("non_spoken_steps"), "non_spoken_ms": m.get("non_spoken_ms"),
                       "tts_ms": m.get("cost_tts_ms"), "tts_audio_tokens": None,
                       "t2w_ms": m.get("cost_token2wav_ms"), "t2w_events": m.get("t2w_events"),
                       "t2w_release": m.get("t2w_release"), "tools": tool_units.get(u.get("unit"), 0), "session": n, "warm": False,
                       "send_ms": u.get("send_ms"), "start_ms": u.get("start_ms"), "commit_ms": u.get("commit_ms"),
                       "signal_ms": u.get("signal_ms"), "generate_ms": m.get("generate_ms"), "wall_clock_ms": m.get("wall_clock_ms"),
                       "queue_wait_ms": m.get("queue_wait_ms"), "cost_token2wav_ms": m.get("cost_token2wav_ms"), "queue_depth": m.get("queue_depth")}
                if all(row[k] is not None for k in ("enc_wall_ms", "prefill_submit_ms", "spoken_ms", "non_spoken_ms")):
                    row["pipeline_ms"] = round(row["enc_wall_ms"] + row["prefill_submit_ms"] + row["spoken_ms"] + row["non_spoken_ms"], 1)
                    row["generate_residual_ms"] = round(m["generate_ms"] - row["spoken_ms"] - row["non_spoken_ms"], 1) if m.get("generate_ms") is not None else None
                if u.get("send_ms") is not None and u.get("start_ms") is not None:
                    row["client_wait_ms"] = round(u["start_ms"], 1)
                rows.append(row)
            continue
        this = [p for p in prof if p["session"] == n]
        r, err = join_session(units, this, n)
        if err:
            notes.append(f"session {n}: {err}")
            continue
        tool_units = {}
        for t in d.get("tools") or []:
            tool_units[t.get("unit")] = tool_units.get(t.get("unit"), 0) + 1
        for row in r:
            row["session"] = n
            row["tools"] = tool_units.get(row["unit"], 0)
            row["warm"] = False
        rows.extend(r)
    notes.insert(0, f"{staged} sessions read from the metrics-v2 stage fields" if staged else "no stage fields in metrics; joined from server.log [prof] lines")
    return rows, notes


def summarise(rows):
    out = {"units": len(rows)}
    for key in ("vpm_ms", "apm_ms", "enc_wall_ms", "prefill_submit_ms", "spoken_ms", "non_spoken_ms", "tts_ms", "t2w_ms",
                "pipeline_ms", "generate_ms", "wall_clock_ms", "client_wait_ms", "generate_residual_ms", "commit_ms"):
        out[key] = dist([r.get(key) for r in rows])
    # the mean is the cost, the median is the typical unit: both are reported, never one for the other
    groups = {}
    for r in rows:
        groups.setdefault(r["non_spoken_steps"], []).append(r)
    total_ns = sum(r["non_spoken_ms"] for r in rows)
    grows = []
    for steps in sorted(groups):
        g = groups[steps]
        grows.append({"non_spoken_steps": steps, "units": len(g), "frequency": round(len(g) / len(rows), 3),
                      "non_spoken_ms": dist([r["non_spoken_ms"] for r in g]),
                      "non_spoken_share": round(sum(r["non_spoken_ms"] for r in g) / total_ns, 3) if total_ns else None,
                      "ms_per_step": round(sum(r["non_spoken_ms"] for r in g) / sum(r["non_spoken_steps"] for r in g), 1),
                      "client_wait_ms": dist([r["client_wait_ms"] for r in g]), "commit_ms": dist([r["commit_ms"] for r in g]),
                      "kv_len": dist([r["kv_len"] for r in g if r["kv_len"] is not None]), "tools": sum(r["tools"] for r in g),
                      "units_with_tools": sum(1 for r in g if r["tools"]), "inputs": [r["input"] for r in g][:20]})
    out["non_spoken_groups"] = grows
    # spoken decode: per-token slope and the intercept (the prefill drain) by least squares
    pts = [(r["spoken_tokens"], r["spoken_ms"]) for r in rows if r["spoken_tokens"] > 0]
    if len(pts) > 2:
        mx = sum(p[0] for p in pts) / len(pts)
        my = sum(p[1] for p in pts) / len(pts)
        den = sum((p[0] - mx) ** 2 for p in pts)
        slope = sum((p[0] - mx) * (p[1] - my) for p in pts) / den if den else None
        out["spoken_fit"] = {"ms_per_token": round(slope, 2) if slope else None, "intercept_ms": round(my - slope * mx, 1) if slope else None, "n": len(pts)}
        out["spoken_ms_per_token"] = dist([round(r["spoken_ms"] / r["spoken_tokens"], 1) for r in rows if r["spoken_tokens"] > 0])
    # the slowest 5% of units by pipeline time
    s = sorted(rows, key=lambda r: -r["pipeline_ms"])
    top = s[:max(1, len(s) // 20)]
    out["slowest_5pct"] = {"n": len(top), "pipeline_ms": dist([r["pipeline_ms"] for r in top]), "share_of_pipeline_time": round(sum(r["pipeline_ms"] for r in top) / sum(r["pipeline_ms"] for r in rows), 3),
                           "non_spoken_ms_share_within": round(sum(r["non_spoken_ms"] for r in top) / sum(r["pipeline_ms"] for r in top), 3),
                           "spoken_ms_share_within": round(sum(r["spoken_ms"] for r in top) / sum(r["pipeline_ms"] for r in top), 3),
                           "units": [{"session": r["session"], "input": r["input"], "pipeline_ms": r["pipeline_ms"], "non_spoken_steps": r["non_spoken_steps"], "spoken_tokens": r["spoken_tokens"], "tools": r["tools"]} for r in top]}
    # shares of the mean pipeline time
    mean_pipe = out["pipeline_ms"]["mean"]
    out["pipeline_shares"] = {k: round(out[k]["mean"] / mean_pipe, 3) for k in ("enc_wall_ms", "prefill_submit_ms", "spoken_ms", "non_spoken_ms") if out[k]["mean"] is not None}
    # tool events and context length against the long non-spoken groups
    out["tools_vs_long_non_spoken"] = {"units_with_tools": sum(1 for r in rows if r["tools"]),
                                       "units_with_tools_in_long_groups": sum(1 for r in rows if r["tools"] and r["non_spoken_steps"] > 1),
                                       "long_group_units_with_tools": sum(1 for r in rows if r["non_spoken_steps"] > 1 and r["tools"]),
                                       "long_group_units": sum(1 for r in rows if r["non_spoken_steps"] > 1)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    report = {"method": "per-unit join of [prof] stage lines to client unit rows (order within a session); host times; "
                        "prefill figure = enqueue time; spoken/non-spoken include the GPU drain and concurrent vocoder work",
              "runs": []}
    for folder in args.folders:
        rows, notes = join(folder)
        if not rows:
            report["runs"].append({"run": folder.name, "error": "no joined units", "notes": notes})
            continue
        report["runs"].append({"run": folder.name, "notes": notes, **summarise(rows), "units_detail": rows})
    for run in report["runs"]:
        if "error" in run:
            print(run["run"], "ERROR", run["notes"])
            continue
        print(f"\n== {run['run']}  ({run['units']} units, measured sessions)" + (f"  notes: {run['notes']}" if run["notes"] else ""))
        print("stage            mean     p50     p95      max     sum")
        for k in ("vpm_ms", "apm_ms", "enc_wall_ms", "prefill_submit_ms", "spoken_ms", "non_spoken_ms", "tts_ms", "t2w_ms", "pipeline_ms", "generate_ms", "generate_residual_ms", "client_wait_ms", "commit_ms"):
            d = run[k]
            print(f"{k:16s} {str(d['mean']):>7} {str(d['p50']):>7} {str(d['p95']):>7} {str(d['max']):>7} {str(d['sum']):>9}  n={d['n']}")
        print("pipeline shares (of mean):", json.dumps(run["pipeline_shares"]))
        print("spoken fit:", json.dumps(run.get("spoken_fit")), " spoken ms/token dist:", json.dumps(run.get("spoken_ms_per_token")))
        print("non-spoken groups: steps | units | freq | ns mean/p50/p95 | share of ns time | ms/step | client wait mean | commit mean | kv mean | tools")
        for g in run["non_spoken_groups"]:
            d = g["non_spoken_ms"]
            print(f"  {g['non_spoken_steps']:>4} | {g['units']:>3} | {g['frequency']:.2f} | {d['mean']}/{d['p50']}/{d['p95']} | {g['non_spoken_share']:.2f} | {g['ms_per_step']} | "
                  f"{g['client_wait_ms']['mean']} | {g['commit_ms']['mean']} | {g['kv_len']['mean']} | {g['tools']} in {g['units_with_tools']} units")
        print("tools vs long non-spoken:", json.dumps(run["tools_vs_long_non_spoken"]))
        s = run["slowest_5pct"]
        print(f"slowest 5%: {s['n']} units, pipeline mean {s['pipeline_ms']['mean']} ms, {s['share_of_pipeline_time']:.0%} of pipeline time; within them non-spoken {s['non_spoken_ms_share_within']:.0%}, spoken {s['spoken_ms_share_within']:.0%}")
        for u in s["units"]:
            print("   ", json.dumps(u))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
