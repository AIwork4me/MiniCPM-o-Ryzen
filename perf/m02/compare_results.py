"""A/B of two run_bench.py runs (candidate vs baseline), same mode, paired by session order.

    python perf/m02/compare_results.py <baseline-run> <candidate-run> [--mode agent] [--label G01]
        [--bootstrap 5000] [--seed 20260102] [--json out.json]

Warm-up sessions are excluded (file flag, or session 0 when the file carries none). For every metric
present in both, prints P50/P95 of each side, the candidate/baseline ratio of session means and the
one-sided 95% upper bound of that ratio from a session-paired bootstrap. Correctness columns: tool
calls and valid receipts per side. Nothing is read from a printed summary; all values come from the
per-unit rows.
"""
import argparse
import importlib.util
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("analyze_latency", ROOT / "perf" / "m02" / "analyze_latency.py")
analyze = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyze)


def side(folder, mode):
    rows = [s for s in analyze.load(folder, True) if s["mode"] == mode and s["completed"] and not s["warm"]]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--mode", default="agent")
    parser.add_argument("--label", default="candidate")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260102)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    base, cand = side(args.baseline, args.mode), side(args.candidate, args.mode)
    report = {"mode": args.mode, "label": args.label, "baseline": args.baseline.name, "candidate": args.candidate.name,
              "sessions": {"baseline": len(base), "candidate": len(cand)}, "metrics": {}}
    lines = [f"{args.label} vs {args.baseline.name} ({args.mode}, {len(base)} vs {len(cand)} sessions, warm-ups excluded)",
             "| metric | baseline P50/P95 (n) | candidate P50/P95 (n) | ratio of means | upper95 | faster |", "| --- | --- | --- | --- | --- | --- |"]
    for m in analyze.METRICS:
        bv = [v for s in base for v in analyze.values(s, m)]
        cv = [v for s in cand for v in analyze.values(s, m)]
        if not bv or not cv:
            continue
        bd, cd = analyze.dist(bv), analyze.dist(cv)
        bs = [statistics.fmean(analyze.values(s, m)) for s in base if analyze.values(s, m)]
        cs = [statistics.fmean(analyze.values(s, m)) for s in cand if analyze.values(s, m)]
        boot = analyze.bootstrap_ratio(cs, bs, args.bootstrap, args.seed) if bs and cs else None
        report["metrics"][m] = {"baseline": bd, "candidate": cd, "bootstrap": boot}
        lines.append(f"| {m} | {bd['p50']}/{bd['p95']} ({bd['n']}) | {cd['p50']}/{cd['p95']} ({cd['n']}) | "
                     f"{boot['ratio_mean'] if boot else '-'} | {boot['upper95_one_sided'] if boot else '-'} | {boot['a_below_b'] if boot else '-'} |")
    report["correctness"] = {"baseline": {"tools": sum(s["summary"].get("tool_calls") or 0 for s in base), "valid": sum(s["summary"].get("valid_acked") or 0 for s in base)},
                             "candidate": {"tools": sum(s["summary"].get("tool_calls") or 0 for s in cand), "valid": sum(s["summary"].get("valid_acked") or 0 for s in cand)}}
    lines.append(f"| tools valid | {report['correctness']['baseline']['valid']}/{report['correctness']['baseline']['tools']} | "
                 f"{report['correctness']['candidate']['valid']}/{report['correctness']['candidate']['tools']} | | | |")
    text = "\n".join(lines)
    print(text)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
