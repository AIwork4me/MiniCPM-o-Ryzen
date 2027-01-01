"""Latency statistics for M02 runs: percentiles, spread, 95% CI and paired-session bootstrap.

    python perf/m02/analyze_latency.py <run-folder> [<run-folder> ...] [--metrics commit_ms,start_ms,generate_ms,signal_ms]
        [--bootstrap 5000] [--seed 20260102] [--compare chat:agent] [--json out.json]

A run folder is what perf/m02/run_bench.py produced (session-<n>-<mode>.json). Every number is
recomputed from the per-unit rows; nothing is read from a previously printed summary. The paired
bootstrap resamples whole sessions (not units) so that within-session queue growth does not fake
independence, and reports the one-sided 95% upper bound of the latency ratio A/B.
"""
import argparse
import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def dist(values):
    xs = sorted(v for v in values if isinstance(v, (int, float)))
    if not xs:
        return {"n": 0}
    def at(q):  # nearest-rank on the sorted sample
        return xs[min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))]
    mean = statistics.fmean(xs)
    sd = statistics.stdev(xs) if len(xs) > 1 else 0.0
    ci = 1.96 * sd / len(xs) ** 0.5
    return {"n": len(xs), "mean": round(mean, 1), "median": round(at(0.5), 1), "p50": round(at(0.5), 1), "p90": round(at(0.9), 1),
            "p95": round(at(0.95), 1), "p99": round(at(0.99), 1), "min": round(xs[0], 1), "max": round(xs[-1], 1),
            "sd": round(sd, 1), "ci95": [round(mean - ci, 1), round(mean + ci, 1)]}


def load(folder):
    rows = []
    for path in sorted(folder.glob("session-[0-9][0-9]-*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        n, mode = path.stem.split("-")[1], path.stem.split("-")[2]
        units = data.get("units") or []
        plain = {}
        if not data.get("completed"):
            rows.append({"n": int(n), "mode": mode, "completed": False, "failure": data.get("failure"), "units": [], "plain": {}})
            continue
        # plain (chat) mode: audio is echoed by input_id; rebuild per-unit first-signal from the event timeline
        if not units or all(u.get("commit_ms") is None for u in units) and data.get("events"):
            first = {}
            sends = {}
            for ev in data["events"]:
                t, etype = ev[0], ev[1]
                if etype == "sent.input.append":
                    pass
            for u in units:
                sends[u["input"]] = u["send_ms"]
            for u in units:
                first[u["input"]] = None
            rows.append({"n": int(n), "mode": mode, "completed": True, "init_ms": data.get("init_ms"), "units": units,
                         "plain": data.get("plain_audio") or {}, "done": data.get("done_events") or [], "events": data.get("events") or [],
                         "summary": data.get("summary") or {}, "counts": data.get("counts") or {}})
            continue
        rows.append({"n": int(n), "mode": mode, "completed": True, "init_ms": data.get("init_ms"), "units": units,
                     "plain": data.get("plain_audio") or {}, "done": data.get("done_events") or [], "events": data.get("events") or [],
                     "summary": data.get("summary") or {}, "counts": data.get("counts") or {}})
    return rows


def per_session(row, metrics):
    out = {}
    for m in metrics:
        vals = [u.get(m) for u in row["units"] if isinstance(u.get(m), (int, float))]
        out[m] = dist(vals)
    return out


def bootstrap_ratio(a, b, resamples, seed):
    """Paired by session index: a[i]/b[i] on the mean of each session; one-sided 95% upper bound."""
    rng = random.Random(seed)
    k = min(len(a), len(b))
    if k == 0:
        return None
    pairs = [(a[i], b[i]) for i in range(k) if b[i] > 0]
    if not pairs:
        return None
    ratios = []
    for _ in range(resamples):
        sample = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        ra = statistics.fmean(x for x, _ in sample)
        rb = statistics.fmean(y for _, y in sample)
        ratios.append(ra / rb if rb else float("inf"))
    ratios.sort()
    point = statistics.fmean(x for x, _ in pairs) / statistics.fmean(y for _, y in pairs)
    return {"pairs": len(pairs), "resamples": resamples, "seed": seed, "ratio_mean": round(point, 4),
            "upper95_one_sided": round(ratios[int(0.95 * (len(ratios) - 1))], 4), "a_below_b": ratios[int(0.95 * (len(ratios) - 1))] < 1}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--metrics", default="commit_ms,start_ms,generate_ms,signal_ms")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260102)
    parser.add_argument("--compare", default="chat:agent", help="A:B modes for the paired ratio (A/B < 1 means A faster)")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    metrics = [m for m in args.metrics.split(",") if m]
    report = {"runs": [], "metrics": metrics}
    pooled = {}
    for folder in args.folders:
        rows = load(folder)
        entry = {"folder": folder.name, "sessions": []}
        for row in rows:
            s = {"n": row["n"], "mode": row["mode"], "completed": row["completed"], "failure": row.get("failure"), "init_ms": row.get("init_ms")}
            if row["completed"]:
                s.update(per_session(row, metrics))
                s["units"] = len(row["units"])
                s["plain_first_signal"] = row["plain"].get("first_signal_ms") if row["plain"] else None
                s["done_events"] = len(row["done"])
                s["tools"] = row["summary"].get("tool_calls")
                s["valid_acked"] = row["summary"].get("valid_acked")
                for m in metrics:
                    pooled.setdefault(row["mode"], []).append([u.get(m) for u in row["units"] if isinstance(u.get(m), (int, float))])
                    if m == "signal_ms" and row["mode"] == "chat":
                        pass
            entry["sessions"].append(s)
        report["runs"].append(entry)
    report["pooled"] = {mode: {m: dist([v for sess in sessions for v in (sess if False else [])]) for m in []} for mode, sessions in []}
    pooled_out = {}
    for mode, sessions in pooled.items():
        pooled_out[mode] = {}
        for i, m in enumerate(metrics):
            pooled_out[mode][m] = dist([sess[i] for sess in sessions for sess in [sess] for _ in [0]][0] if False else
                                       [v for sess in sessions for v in ([sess[i]] if isinstance(sess[i], list) else [])])
    report["pooled"] = pooled_out
    a_mode, b_mode = (args.compare.split(":") + [None])[:2]
    if a_mode in pooled and b_mode in pooled and b_mode:
        comp = {}
        for i, m in enumerate(metrics):
            a = [statistics.fmean(s[i]) if s[i] else None for s in pooled[a_mode]]
            b = [statistics.fmean(s[i]) if s[i] else None for s in pooled[b_mode]]
            pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
            if pairs:
                comp[m] = bootstrap_ratio([x for x, _ in pairs], [y for _, y in pairs], args.bootstrap, args.seed)
        report["compare"] = {"a": a_mode, "b": b_mode, **comp}
    text = json.dumps(report, ensure_ascii=False, indent=1)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n", encoding="utf-8")
    # console table
    print("run | n | mode | units | " + " | ".join(f"{m} P50/P95" for m in metrics) + " | plain first-signal P50/P95 | tools | done")
    for run in report["runs"]:
        for s in run["sessions"]:
            if not s["completed"]:
                print(f"{run['folder']} | {s['n']} | {s['mode']} | FAILED {s.get('failure')}")
                continue
            cells = []
            for m in metrics:
                d = s.get(m) or {}
                cells.append(f"{d.get('p50', '-')}/{d.get('p95', '-')}")
            pf = s.get("plain_first_signal") or {}
            print(f"{run['folder']} | {s['n']} | {s['mode']} | {s['units']} | " + " | ".join(cells) +
                  f" | {pf.get('p50', '-')}/{pf.get('p95', '-')} | {s.get('tools')}/{s.get('valid_acked')} | {s.get('done_events')}")
    print("pooled (units):")
    for mode, ms in pooled_out.items():
        print(f"  {mode}: " + ", ".join(f"{m} P50 {d.get('p50')} P95 {d.get('p95')} n={d.get('n')}" for m, d in ms.items()))
    if "compare" in report:
        for m, c in report["compare"].items():
            if isinstance(c, dict):
                print(f"  ratio {a_mode}/{b_mode} {m}: mean {c['ratio_mean']} upper95 {c['upper95_one_sided']} A<B={c['a_below_b']} (pairs={c['pairs']})")


if __name__ == "__main__":
    main()
