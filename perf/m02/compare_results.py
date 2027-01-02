"""A/B of two run_bench.py runs (candidate vs baseline), same mode, paired only after the contract
in perf/m02/pairing.py holds on both sides.

    python perf/m02/compare_results.py <baseline-run> <candidate-run> [--mode agent] [--label G01]
        [--also-baseline FOLDER ...] [--also-candidate FOLDER ...] [--bootstrap 5000] [--seed 20260102]
        [--json out.json] [--force]

Warm-up sessions are excluded. For every metric present on both sides the table prints pooled
P50/P95 of each side, and for mean, P50 and P95 separately: the candidate/baseline ratio and the
one-sided 95% upper bound of that ratio from a bootstrap that resamples whole session pairs (never
units, and never the mean's bound in place of the P95's). Correctness: tool calls and valid receipts.

Evidence grade of the comparison (also in the JSON): FINAL (>= 25 independent session pairs),
AB_10 (>= 10 pairs), PRELIMINARY (fewer - every screening result; also any comparison that is not
backed by alternating engine processes, or a side whose fingerprint is missing), INVALID (contract
mismatch, a failed session, a contaminated run, an incomplete load picture, a compile that overlapped,
a --functional run, fewer sessions than planned, or a per-unit mapping the validator rejects).

Exit codes: 0 = report written and the comparison is valid at some grade; 2 = the contract does not
hold (no report unless --force); 3 = INVALID for any reason (report written). Automation promotes
nothing unless the exit code is 0.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "perf" / "m02" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


analyze, pairing, validator = _load("analyze_latency"), _load("pairing"), _load("validate_metrics")


def measured(folder, mode):
    return [s for s in analyze.load(folder, True) if s["mode"] == mode and s["completed"] and not s["warm"]]


def run_verdict(folder):
    """One verdict for one run from everything the runner recorded. `any` true = not a timing result.
    Load: a foreign process on the engine's adapter (>= 5%) or on another adapter such as the NPU
    (>= 20%), in the before/after snapshots or in the continuous per-second record; a missing phase
    (before, during, after) or an unreadable counter is not a clean window; a compile that overlapped
    the run invalidates it. --functional runs are correctness-only. Every planned session must have
    completed, and validate_metrics must accept the per-unit mapping. Runs made before load.json
    existed are judged from their snapshots only and downgraded (never promoted above PRELIMINARY)."""
    ident = pairing._json(folder / "identity.json")
    result = pairing._json(folder / "result.json")
    load = pairing._json(folder / "load.json")
    checks, downgraded = {}, []
    if load:
        if "phases" in load:
            checks["monitoring_complete"] = bool(load.get("monitoring_complete"))
        else:
            # a load.json written before the after-snapshot ordering fix: reconstruct from result.json
            samples = int(((result.get("metrics") or {}).get("samples")) or 0)
            legacy = bool(ident.get("gpu_busy_before") is not None) and bool(result.get("gpu_busy_after") is not None) and samples > 0
            checks["monitoring_complete"] = legacy
            if legacy:
                downgraded.append("load.json without phase record: judged from snapshots + metrics.csv")
        checks["load_clean"] = not load.get("contaminated") and not load.get("hot_snapshots") and not load.get("contaminated")
    else:
        foreign = []
        for phase, rows in (("before", ident.get("gpu_busy_before") or []), ("after", result.get("gpu_busy_after") or [])):
            for r in rows:
                if r.get("engtype") in ("compute", "copy", "video_decode", "video_encode", "3d") and float(r.get("pct") or 0) >= 5:
                    foreign.append({"phase": phase, **r})
        checks["load_clean"] = not foreign
        downgraded.append("no load.json: snapshots only, no continuous record")
    checks["timing_run"] = not bool(result.get("functional_only"))
    checks["no_build_overlap"] = not bool(result.get("load_during_build"))
    planned = [s for s in (ident.get("sessions") or []) if not s.get("warm")]
    done = [s for s in (result.get("sessions") or []) if s.get("completed") and not s.get("warm")]
    checks["all_planned_sessions_completed"] = (not planned) or (len(done) == len(planned))
    checks["stage_completed"] = bool(result.get("stage_completed"))
    mapping = validator.validate(folder)
    checks["validate_metrics"] = bool(mapping["ok"])
    return {"checks": checks, "downgraded": downgraded, "functional_only": bool(result.get("functional_only")),
            "planned": len(planned), "completed": len(done), "validate": mapping,
            "any": not all(checks.values())}


# kept for the older callers and the unit tests
def contaminated(folder):
    v = run_verdict(folder)
    load = pairing._json(folder / "load.json")
    return {"snapshots": (load or {}).get("hot_snapshots") or [], "continuous": (load or {}).get("contaminated"),
            "functional_only": v["functional_only"], "any": v["any"], "checks": v["checks"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--also-baseline", type=Path, action="append", default=[], help="more runs of the same baseline build")
    parser.add_argument("--also-candidate", type=Path, action="append", default=[], help="more runs of the same candidate build")
    parser.add_argument("--mode", default="agent")
    parser.add_argument("--label", default="candidate")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260102)
    parser.add_argument("--quantile", default=analyze.QUANTILE, choices=(analyze.QUANTILE, analyze.LEGACY_QUANTILE))
    parser.add_argument("--json", type=Path)
    parser.add_argument("--force", action="store_true", help="report anyway (graded INVALID) when the contract does not hold")
    parser.add_argument("--variable-toggle", help="environment key that is the variable under test on one binary (A/B by env); it may differ")
    args = parser.parse_args()
    bases = [args.baseline, *args.also_baseline]
    cands = [args.candidate, *args.also_candidate]
    check = pairing.pair_runs(bases, cands, args.mode, args.variable_toggle)
    base = [s for f in bases for s in measured(f, args.mode)]
    cand = [s for f in cands for s in measured(f, args.mode)]
    verdicts = {f: run_verdict(f) for f in bases + cands}
    pollution = {f.name: {"any": v["any"], "checks": v["checks"], "functional_only": v["functional_only"]} for f, v in verdicts.items()}
    valid = check["ok"] and not any(v["any"] for v in verdicts.values())
    pairs = len(check["pairs"]) if check["ok"] else 0
    grade = analyze.evidence_level(pairs, valid)
    caps = []
    # AB_10 and FINAL need independent alternating engine processes: one process running three
    # sessions and then the other process running three shares a warm process on each side
    if valid and check.get("schedule") != "alternating" and pairs >= analyze.EVIDENCE[-1][0]:
        caps.append(f"schedule={check.get('schedule')} (not alternating processes)")
    downgraded = sorted(set(check["downgraded"]) | {f.name for f, v in verdicts.items() if v["downgraded"]})
    if valid and downgraded and pairs >= 10:
        caps.append("missing fingerprint or legacy load record on " + ", ".join(downgraded))
    if valid and caps and grade != "PRELIMINARY":
        grade = "PRELIMINARY"
    report = {"mode": args.mode, "label": args.label, "quantile": args.quantile, "evidence": grade, "caps": caps,
              "baseline": [f.name for f in bases], "candidate": [f.name for f in cands],
              "schedule": check.get("schedule"), "processes": check.get("processes"), "pairing": check, "load": pollution,
              "verdicts": {f.name: {"checks": v["checks"], "downgraded": v["downgraded"], "planned": v["planned"], "completed": v["completed"]} for f, v in verdicts.items()},
              "sessions": {"baseline": len(base), "candidate": len(cand)}, "metrics": {}}
    head = (f"{args.label} vs {', '.join(report['baseline'])} ({args.mode}, {len(base)} vs {len(cand)} measured sessions, warm-ups excluded, "
            f"quantile={args.quantile})")
    lines = [head, f"evidence: {grade} (pairs={pairs}, schedule={check.get('schedule')}, processes={json.dumps(check.get('processes'))})"]
    if caps:
        lines.append("capped at PRELIMINARY: " + "; ".join(caps))
    if check.get("variable_toggle"):
        vt = check["variable_toggle"]
        lines.append(f"variable (one binary, environment): {vt['key']} baseline={vt['values']['baseline']} candidate={vt['values']['candidate']}")
    if check["mismatches"] or check["failed"] or check["warnings"]:
        lines.append("contract: " + ("; ".join(check["mismatches"] + check["failed"]) or "holds"))
        if check["warnings"]:
            lines.append("warnings: " + "; ".join(check["warnings"]))
    failed_checks = {f.name: [n for n, c in v["checks"].items() if not c] for f, v in verdicts.items()}
    failed_checks = {k: v for k, v in failed_checks.items() if v}
    if failed_checks:
        lines.append("run checks failed: " + "; ".join(f"{k}: {v}" for k, v in failed_checks.items()))
    dirty = [f"{f.name}: {pairing._json(f / 'load.json').get('hot_snapshots')}" for f in bases + cands if (pairing._json(f / "load.json") or {}).get("hot_snapshots")]
    if dirty:
        lines.append("foreign GPU/NPU load in snapshots: " + "; ".join(dirty))
    lines += ["variable: baseline exe " + check["variable"]["baseline"]["exe_sha256"][:12] + " candidate exe " + check["variable"]["candidate"]["exe_sha256"][:12],
              "| metric | stat | baseline | candidate | ratio cand/base | upper95 (session-paired bootstrap) | faster |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for m in analyze.METRICS:
        if not any(analyze.values(s, m) for s in base) or not any(analyze.values(s, m) for s in cand):
            continue
        boot = analyze.paired_bootstrap(base, cand, m, args.bootstrap, args.seed, args.quantile) if check["ok"] else None
        report["metrics"][m] = {"baseline": analyze.dist([v for s in base for v in analyze.values(s, m)], args.quantile),
                                "candidate": analyze.dist([v for s in cand for v in analyze.values(s, m)], args.quantile), "paired": boot}
        b, c = report["metrics"][m]["baseline"], report["metrics"][m]["candidate"]
        for st in ("mean", "p50", "p95", "p99"):
            r = boot["ratio"][st] if boot else None
            u = boot["upper95_one_sided"][st] if boot else None
            lines.append(f"| {m} | {st} | {b.get(st, '-')} (n={b.get('n', 0)}) | {c.get(st, '-')} (n={c.get('n', 0)}) | {r if r is not None else '-'} | "
                         f"{u if u is not None else '-'} | {boot['candidate_below_baseline'][st] if boot else '-'} |")
    report["correctness"] = {"baseline": {"tools": sum(s["summary"].get("tool_calls") or 0 for s in base), "valid": sum(s["summary"].get("valid_acked") or 0 for s in base)},
                             "candidate": {"tools": sum(s["summary"].get("tool_calls") or 0 for s in cand), "valid": sum(s["summary"].get("valid_acked") or 0 for s in cand)}}
    lines.append(f"| tools valid | | {report['correctness']['baseline']['valid']}/{report['correctness']['baseline']['tools']} | "
                 f"{report['correctness']['candidate']['valid']}/{report['correctness']['candidate']['tools']} | | | |")
    text = "\n".join(lines)
    print(text)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    # the structured conclusion decides the exit code, not the flag that let the report be written
    if not check["ok"]:
        sys.exit(3 if args.force else 2)
    if grade == "INVALID":
        sys.exit(3)


if __name__ == "__main__":
    main()
