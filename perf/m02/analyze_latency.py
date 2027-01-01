"""Latency statistics for M02 runs: percentiles, spread, 95% CI and a paired-session bootstrap.

    python perf/m02/analyze_latency.py <run-folder> [...] [--compare chat:agent] [--json out.json]
        [--bootstrap 5000] [--seed 20260102]

A run folder is what perf/m02/run_bench.py produced: session-<n>-<mode>.json. Agent mode keeps the
engine's per-unit rows (commit/start/generate/first signal, each relative to that unit's send);
chat mode keeps the echoed-audio rows (plain_units). Every value is relative to its unit's send
time. The bootstrap resamples whole sessions, never units, so queue growth inside one session
cannot fake independence; it reports the one-sided 95% upper bound of the mean ratio A/B.
"""
import argparse
import json
import random
import statistics
import sys
from pathlib import Path

METRICS = ("commit_ms", "start_ms", "wall_clock_ms", "generate_ms", "signal_ms")


def dist(values):
    xs = sorted(v for v in values if isinstance(v, (int, float)))
    if not xs:
        return {"n": 0}

    def at(q):  # nearest rank on the sorted sample
        return xs[min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))]

    mean = statistics.fmean(xs)
    sd = statistics.stdev(xs) if len(xs) > 1 else 0.0
    half = 1.96 * sd / len(xs) ** 0.5
    return {"n": len(xs), "mean": round(mean, 1), "p50": round(at(0.5), 1), "p90": round(at(0.9), 1), "p95": round(at(0.95), 1),
            "p99": round(at(0.99), 1), "min": round(xs[0], 1), "max": round(xs[-1], 1), "sd": round(sd, 1),
            "ci95": [round(mean - half, 1), round(mean + half, 1)]}


def load(folder, skip_first=False):
    out = []
    for path in sorted(folder.glob("session-[0-9][0-9]-*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        _, n, mode = path.stem.split("-")
        warm = bool(d["warm"]) if "warm" in d else (int(n) == 0 and skip_first)
        out.append({"folder": folder.name, "n": int(n), "mode": mode, "warm": warm, "completed": bool(d.get("completed")), "failure": d.get("failure"),
                    "init_ms": d.get("init_ms"), "summary": d.get("summary") or {}, "units": d.get("units") or [],
                    "plain_units": d.get("plain_units") or [], "done": len(d.get("done_events") or []), "counts": d.get("counts") or {}})
    return out


def values(session, metric):
    """Per-unit values of one metric; chat mode maps generate/commit to nothing and signal to the echoed rows."""
    rows = session["units"] if session["mode"] == "agent" else session["plain_units"]
    out = []
    for u in rows:
        v = u.get(metric)
        if isinstance(v, (int, float)):
            out.append(v)
        elif metric in ("wall_clock_ms", "generate_ms") and isinstance((u.get("metrics") or {}).get(metric), (int, float)):
            out.append(u["metrics"][metric])
    return out


def session_means(sessions, metric):
    xs = [statistics.fmean(values(s, metric)) for s in sessions if values(s, metric)]
    return xs


def bootstrap_ratio(a, b, resamples, seed):
    rng = random.Random(seed)
    pairs = [(x, y) for x, y in zip(a, b) if isinstance(x, (int, float)) and isinstance(y, (int, float)) and y > 0]
    if not pairs:
        return None
    ratios = []
    for _ in range(resamples):
        sample = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        ra, rb = statistics.fmean(x for x, _ in sample), statistics.fmean(y for _, y in sample)
        ratios.append(ra / rb if rb else float("inf"))
    ratios.sort()
    upper = ratios[int(0.95 * (len(ratios) - 1))]
    return {"pairs": len(pairs), "resamples": resamples, "seed": seed,
            "ratio_mean": round(statistics.fmean(x for x, _ in pairs) / statistics.fmean(y for _, y in pairs), 4),
            "upper95_one_sided": round(upper, 4), "a_below_b": upper < 1}


def analyze(folders, compare, resamples, seed, skip_first=True):
    sessions = [s for folder in folders for s in load(folder, skip_first)]
    report = {"sessions": [], "pooled": {}, "compare": {}}
    measured = {"chat": [], "agent": []}
    for s in sessions:
        row = {"folder": s["folder"], "n": s["n"], "mode": s["mode"], "warm": s["warm"], "completed": s["completed"], "failure": s["failure"],
               "init_ms": s["init_ms"], "done_events": s["done"], "tools": s["summary"].get("tool_calls"),
               "valid_acked": s["summary"].get("valid_acked")}
        for m in METRICS:
            row[m] = dist(values(s, m))
        row["units"] = len(s["units"] if s["mode"] == "agent" else [u for u in s["plain_units"] if u.get("audio_chunks")])
        if s["completed"] and not s["warm"]:
            measured[s["mode"]].append(s)
        report["sessions"].append(row)
    for mode, rows in measured.items():
        if not rows:
            continue
        report["pooled"][mode] = {"sessions": len(rows), **{m: dist([v for s in rows for v in values(s, m)]) for m in METRICS},
                                  "tools": sum(s["summary"].get("tool_calls") or 0 for s in rows),
                                  "valid_acked": sum(s["summary"].get("valid_acked") or 0 for s in rows),
                                  "done_events": sum(s["done"] for s in rows)}
    a_mode, b_mode = (compare.split(":") + [None])[:2]
    if a_mode in measured and b_mode in measured and b_mode:
        # Pair the k-th measured session of each mode; sessions are ordered per run folder.
        comp = {}
        for m in METRICS:
            a = session_means(measured[a_mode], m)
            b = session_means(measured[b_mode], m)
            comp[m] = bootstrap_ratio(a, b, resamples, seed) if a and b else None
        report["compare"] = {"a": a_mode, "b": b_mode, "metrics": comp}
    return report


def table(report):
    lines = ["run | n | mode | units | " + " | ".join(f"{m} P50/P95 (n)" for m in METRICS) + " | tools | done | init ms"]
    for s in report["sessions"]:
        if s["warm"]:
            continue
        if not s["completed"]:
            lines.append(f"{s['folder']} | {s['n']} | {s['mode']} | FAILED: {s.get('failure')}")
            continue
        cells = [f"{s[m].get('p50', '-')}/{s[m].get('p95', '-')} ({s[m].get('n', 0)})" for m in METRICS]
        lines.append(f"{s['folder']} | {s['n']} | {s['mode']} | {s['units']} | " + " | ".join(cells) +
                     f" | {s['tools']}/{s['valid_acked']} | {s['done_events']} | {s['init_ms']}")
    lines.append("pooled (units of completed sessions):")
    for mode, p in report["pooled"].items():
        lines.append(f"  {mode} [{p['sessions']} sessions, tools {p['tools']}/{p['valid_acked']}, done {p['done_events']}]: " +
                     ", ".join(f"{m} P50 {p[m].get('p50', '-')} P95 {p[m].get('p95', '-')} (n={p[m].get('n', 0)})" for m in METRICS))
    if report["compare"]:
        c = report["compare"]
        lines.append(f"paired bootstrap by session, ratio {c['a']}/{c['b']} (one-sided 95% upper bound; < 1 means {c['a']} faster):")
        for m, r in c["metrics"].items():
            lines.append(f"  {m}: " + (f"ratio {r['ratio_mean']} upper95 {r['upper95_one_sided']} below={r['a_below_b']} (pairs={r['pairs']})" if r else "no complete pairs"))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--compare", default="chat:agent")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260102)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--no-skip-first", action="store_true", help="count session 0 when the file carries no warm flag")
    args = parser.parse_args()
    report = analyze(args.folders, args.compare, args.bootstrap, args.seed, not args.no_skip_first)
    print(table(report))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
