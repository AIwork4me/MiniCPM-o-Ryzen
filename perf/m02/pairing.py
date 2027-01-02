"""Pairing contract for M02 A/B comparisons: what must be identical on both sides before any
two sessions may be called a pair, and what is allowed to differ (the variable under test).

    from pairing import contract, pair_runs, pairing_id

Checked (hard, a mismatch refuses the comparison):
  input_sha256      the replay packet (fixture hash)
  input_ids         the number and the order of input ids, read from the run's inputs.json copy
  work              scene id (001-backpack, 002-speed, ...)
  reference_sha256  the reference voice every session.init carries
  bench_sha256, fc_bench_sha256   the test contract (client code)
  command           the engine command line (server flags, ports templated out)
  toggles           environment toggles the runner set
  interval_ms       the input cadence
  slices            session max_slice_nums (the effective visual configuration)
  vendor_env        the vendor environment keys the engine ran with (paths scrubbed)
  runtime_digest    the HIP runtime actually beside the engine and loaded (amdhip64_7, rocm_kpack,
                    amd_comgr, rocBLAS, hipBLAS, ...): hashes only, the engine exe excluded
  session_config    the session_config the engine echoed in session.created, per paired session
  init_digest       what the client put on the wire in session.init (audio bytes hashed), per session
  mode              chat / agent
  model_sha256      the main GGUF: a mismatch refuses; a side that never recorded it is a warning
                    and caps the evidence grade (historical runs are kept, never promoted)
Planned vs completed: every session the runner planned (identity.sessions) must have completed.
The variable: exe_sha256 and engine_dirty_sha256 (they are printed with every comparison). A
one-binary experiment (variable_toggle) must have the same binary on both sides.

Every paired session must have completed on both sides. Failed or missing sessions are listed
and abort the pairing; nothing is dropped silently and nothing is zipped to the shorter side.

Schedule: "alternating" needs at least two engine processes per side whose start times interleave.
One process running three sessions and then the other process running three is "blocked": the
sessions share a warm process and are not three independent pairs.

    python perf/m02/pairing.py <baseline-run> <candidate-run> [--mode agent]
"""
import argparse
import hashlib
import json
from pathlib import Path

EXE = "llama-omni-server.exe"


def _json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def runtime_digest(identity, result):
    """Hash of the runtime a run actually used: the DLLs staged beside the engine (minus the engine
    itself, which is the variable) plus the modules the loader evidence shows in the health phase."""
    beside = {k: v for k, v in ((identity.get("runtime") or {}).get("beside") or {}).items() if k != EXE}
    loaded = sorted((m["name"], m["category"], m.get("sha256")) for m in
                    ((result.get("phases") or {}).get("health") or {}).get("modules") or [] if m["name"] != EXE)
    return _digest({"mode": (identity.get("runtime") or {}).get("mode"), "beside": beside, "loaded": loaded})


def contract(folder, mode):
    """Everything about one run that is not the variable under test."""
    identity = _json(folder / "identity.json")
    result = _json(folder / "result.json")
    inputs = _json(folder / "inputs.json")
    sessions = []
    for s in result.get("sessions", []):
        if s.get("mode") != mode:
            continue
        path = folder / f"session-{s['n']:02d}-{mode}.json"
        data = _json(path)
        sessions.append({"n": s["n"], "warm": bool(s.get("warm")), "completed": bool(s.get("completed")) and bool(data),
                         "failure": s.get("failure"), "session_config": _digest(s.get("session_config")),
                         "init_digest": data.get("init_sha256"), "init_ms": s.get("init_ms"), "exe_sha256": identity.get("exe_sha256")})
    planned = [s for s in (identity.get("sessions") or []) if s.get("mode") == mode]
    # None when the runner left no plan (older identity.json): nothing to compare against
    planned_measured = sum(1 for s in planned if not s.get("warm")) if identity.get("sessions") else None
    return {"folder": folder.name, "started_ns": int(folder.name.split("-")[0]) if folder.name.split("-")[0].isdigit() else 0,
            "input_sha256": identity.get("input_sha256"), "input_ids": [u.get("input_id") for u in inputs] if isinstance(inputs, list) else None,
            "work": identity.get("work"), "reference_sha256": identity.get("reference_sha256"),
            "bench_sha256": identity.get("bench_sha256"), "fc_bench_sha256": identity.get("fc_bench_sha256"),
            "command": identity.get("command"), "toggles": identity.get("toggles"), "model_sha256": identity.get("model_sha256"),
            "interval_ms": identity.get("interval_ms"), "slices": identity.get("slices"), "vendor_env": identity.get("vendor_env"),
            "runtime_digest": runtime_digest(identity, result), "extra_dlls": sorted((identity.get("extra_dlls") or {}).keys()),
            "planned": len(planned), "planned_measured": planned_measured,
            "variable": {"exe_sha256": identity.get("exe_sha256"), "engine_dirty_sha256": (identity.get("src") or {}).get("numstat_sha256"),
                         "engine_commit": (identity.get("src") or {}).get("head")},
            "sessions": sessions}


SAME = ("input_sha256", "input_ids", "work", "reference_sha256", "bench_sha256", "fc_bench_sha256", "command", "toggles",
        "interval_ms", "slices", "vendor_env", "runtime_digest")


def pair_runs(baseline, candidate, mode, variable_toggle=None):
    """Returns dict(ok, mismatches, warnings, downgraded, pairs, failed, alternating). baseline/candidate: lists of
    folders. variable_toggle: the environment key(s) that are the variable under test (an A/B on one
    binary, e.g. GGML_M02_MMVQ_OFF; several keys as "A,B" for a multi-arm switch); they may differ and
    are reported as the variable, and the binary must be the same on both sides."""
    keys = [k for k in (variable_toggle or "").split(",") if k]
    variable_toggle = keys or None
    bases = [contract(Path(f), mode) for f in baseline]
    cands = [contract(Path(f), mode) for f in candidate]
    out = {"mode": mode, "mismatches": [], "warnings": [], "downgraded": [], "pairs": [], "failed": [], "ok": True}
    ref = bases[0]
    def same_value(c, key):
        if variable_toggle and key in ("toggles", "vendor_env"):
            # drop the variable(s) under test from the comparison; every other toggle must still match
            return {k: v for k, v in (c[key] or {}).items() if k not in keys}
        return c[key]
    for side in ("baseline", "candidate"):
        for c in (bases if side == "baseline" else cands):
            for key in SAME:
                if same_value(c, key) != same_value(ref, key):
                    out["mismatches"].append(f"{key}: {c['folder']}={_short(same_value(c, key))} vs {ref['folder']}={_short(same_value(ref, key))}")
            # the model is checked for every run on both sides, whatever the experiment
            if c["model_sha256"] is None:
                out["warnings"].append(f"{c['folder']}: model_sha256 not recorded in identity.json (older runner)")
                out["downgraded"].append(c["folder"])
            elif ref["model_sha256"] is None:
                out["warnings"].append(f"{ref['folder']}: model_sha256 not recorded in identity.json (older runner)")
                out["downgraded"].append(ref["folder"])
            elif c["model_sha256"] != ref["model_sha256"]:
                out["mismatches"].append(f"model_sha256: {c['folder']}={c['model_sha256'][:12]} vs {ref['folder']}={ref['model_sha256'][:12]}")
            # every planned session must be present and completed: a short run is not a pair
            measured = [s for s in c["sessions"] if not s["warm"]]
            if c["planned_measured"] is not None and len(measured) != c["planned_measured"]:
                out["mismatches"].append(f"planned measured sessions: {c['folder']} planned {c['planned_measured']} present {len(measured)}")
    if variable_toggle:
        values = {side: [{k: (c["toggles"] or {}).get(k) for k in keys} for c in cs] for side, cs in (("baseline", bases), ("candidate", cands))}
        out["variable_toggle"] = {"key": ",".join(keys), "keys": keys, "values": values}
        if all(len({str(v[k]) for vs in values.values() for v in vs}) < 2 for k in keys):
            out["mismatches"].append(f"variable_toggle {variable_toggle} does not differ between the sides")
        binaries = {(c["variable"]["exe_sha256"], c["variable"]["engine_dirty_sha256"]) for c in bases + cands}
        if len(binaries) != 1:
            out["mismatches"].append("variable_toggle: a one-binary experiment must use the same exe on both sides: " +
                                     ", ".join(f"{c['folder']}={str(c['variable']['exe_sha256'])[:12]}" for c in bases + cands))
    b_measured = [s for c in bases for s in c["sessions"] if not s["warm"]]
    c_measured = [s for c in cands for s in c["sessions"] if not s["warm"]]
    for s in b_measured + c_measured:
        if not s["completed"]:
            out["failed"].append(f"{_side_of(s, bases, cands)} session n={s['n']}: {s.get('failure') or 'missing session file'}")
    if len(b_measured) != len(c_measured):
        out["mismatches"].append(f"measured session count: baseline {len(b_measured)} vs candidate {len(c_measured)} (no truncation to the shorter side)")
    for b, c in zip(b_measured, c_measured):
        if b["session_config"] != c["session_config"]:
            out["mismatches"].append(f"session_config differs at pair n={b['n']}/{c['n']}")
        if b["init_digest"] != c["init_digest"]:
            out["mismatches"].append(f"session.init payload differs at pair n={b['n']}/{c['n']}")
    out["ok"] = not out["mismatches"] and not out["failed"]
    if out["ok"]:
        out["pairs"] = [{"id": pairing_id(bases, cands, i), "baseline": f"{_folder_of(b, bases)}#n{b['n']}", "candidate": f"{_folder_of(c, cands)}#n{c['n']}"}
                        for i, (b, c) in enumerate(zip(b_measured, c_measured))]
    starts = sorted([(c["started_ns"], "A" if c in bases else "B") for c in bases + cands])
    interleaved = len(starts) > 1 and all(starts[i][1] != starts[i + 1][1] for i in range(len(starts) - 1))
    processes = {"baseline": len(bases), "candidate": len(cands)}
    if interleaved and min(processes.values()) >= 2:
        out["schedule"] = "alternating"
    elif processes["baseline"] == 1 and processes["candidate"] == 1:
        out["schedule"] = "blocked"
    else:
        out["schedule"] = "mixed"
    out["processes"] = {**processes, "sessions_per_process": {"baseline": [len([s for s in c["sessions"] if not s["warm"]]) for c in bases],
                                                              "candidate": [len([s for s in c["sessions"] if not s["warm"]]) for c in cands]}}
    out["variable"] = {"baseline": ref["variable"], "candidate": cands[0]["variable"]}
    if ref["extra_dlls"] != cands[0]["extra_dlls"]:
        out["variable"]["extra_dlls"] = {"baseline": ref["extra_dlls"], "candidate": cands[0]["extra_dlls"]}
    return out


def pairing_id(bases, cands, i):
    return _digest({"b": [c["folder"] for c in bases], "c": [c["folder"] for c in cands], "i": i})


def _side_of(s, bases, cands):
    for c in bases:
        if s in c["sessions"]:
            return "baseline " + c["folder"]
    return "candidate " + next(c["folder"] for c in cands if s in c["sessions"])


def _folder_of(s, sides):
    return next(c["folder"] for c in sides if s in c["sessions"])


def _short(v):
    text = json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v
    return text if len(text) <= 48 else text[:45] + "..."


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--mode", default="agent")
    parser.add_argument("--variable-toggle", help="environment key that is the variable under test (may differ)")
    args = parser.parse_args()
    report = pair_runs([args.baseline], [args.candidate], args.mode, args.variable_toggle)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    raise SystemExit(0 if report["ok"] else 2)


if __name__ == "__main__":
    main()
