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
AB_10 (>= 10 pairs), PRELIMINARY (fewer - every screening result), INVALID (contract mismatch,
a failed session, or a contaminated run). A mismatch or failed session exits with code 2 unless
--force, in which case the report is still written but graded INVALID.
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


analyze, pairing = _load("analyze_latency"), _load("pairing")


def measured(folder, mode):
    return [s for s in analyze.load(folder, True) if s["mode"] == mode and s["completed"] and not s["warm"]]


def contaminated(folder):
    """A run whose load picture shows a foreign process on the engine's adapter (>= 5%), or on
    another adapter such as the NPU (>= 20%), in the before/after snapshots or in the continuous
    per-second record. Runs made before load.json existed are judged from their snapshots only,
    with no adapter knowledge, so anything >= 5% on any engine counts (conservative)."""
    load = pairing._json(folder / "load.json")
    if load:
        return {"snapshots": load.get("hot_snapshots") or [], "continuous": load.get("contaminated"),
                "functional_only": bool((pairing._json(folder / "result.json") or {}).get("functional_only")),
                "any": bool(load.get("contaminated")) or bool((pairing._json(folder / "result.json") or {}).get("functional_only"))}
    ident = pairing._json(folder / "identity.json")
    result = pairing._json(folder / "result.json")
    foreign = []
    for phase, rows in (("before", ident.get("gpu_busy_before") or []), ("after", result.get("gpu_busy_after") or [])):
        for r in rows:
            if r.get("engtype") in ("compute", "copy", "video_decode", "video_encode", "3d") and float(r.get("pct") or 0) >= 5:
                foreign.append({"phase": phase, **r})
    return {"snapshots": foreign, "continuous": None, "any": bool(foreign)}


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
    pollution = {f.name: contaminated(f) for f in bases + cands}
    valid = check["ok"] and not any(p["any"] for p in pollution.values())
    grade = analyze.evidence_level(len(check["pairs"]) if check["ok"] else 0, valid)
    report = {"mode": args.mode, "label": args.label, "quantile": args.quantile, "evidence": grade,
              "baseline": [f.name for f in bases], "candidate": [f.name for f in cands],
              "schedule": check.get("schedule"), "pairing": check, "load": pollution,
              "sessions": {"baseline": len(base), "candidate": len(cand)}, "metrics": {}}
    head = (f"{args.label} vs {', '.join(report['baseline'])} ({args.mode}, {len(base)} vs {len(cand)} measured sessions, warm-ups excluded, "
            f"quantile={args.quantile})")
    lines = [head, f"evidence: {grade} (pairs={len(check['pairs'])}, schedule={check.get('schedule')})"]
    if check.get("variable_toggle"):
        vt = check["variable_toggle"]
        lines.append(f"variable (one binary, environment): {vt['key']} baseline={vt['values']['baseline']} candidate={vt['values']['candidate']}")
    if check["mismatches"] or check["failed"] or check["warnings"]:
        lines.append("contract: " + ("; ".join(check["mismatches"] + check["failed"]) or "holds"))
        if check["warnings"]:
            lines.append("warnings: " + "; ".join(check["warnings"]))
    dirty = [f"{k}: {v['snapshots']}" for k, v in pollution.items() if v["snapshots"]]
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
    if not check["ok"] and not args.force:
        sys.exit(2)


if __name__ == "__main__":
    main()
