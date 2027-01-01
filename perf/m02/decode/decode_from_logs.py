"""Decode cost of the engine from its own [prof] lines, without new GPU work.

    python perf/m02/decode/decode_from_logs.py <run-folder> [...] [--skip 19] [--json out.json]

The spoken segment prints `llm decode (fc spoken) n_past=A->B tokens=N ms=X`. X contains the MoE
prefill of the same unit, which the asynchronous HIP queue only drains when the first token is
sampled (see docs/performance/M02_P0_MEASUREMENT.md §2), so X = prefill_drain + decode_ms_per_token
* N is fitted by least squares over the measured sessions: the slope is the steady-state decode
cost per spoken token, the intercept the prefill drain. Non-spoken segments are grouped by their
(tokens, steps) signature and reported as medians, because their step count varies.
"""
import argparse
import json
import re
import statistics as st
import sys
from pathlib import Path

SPOKEN = re.compile(r"\[prof\] llm decode \(fc spoken\) n_past=(\d+)->(\d+) tokens=(\d+) ms=([\d.]+)")
NONSPOKEN = re.compile(r"\[prof\] llm decode \(fc non-spoken\) n_past=(\d+)->(\d+) tokens=(\d+) ms=([\d.]+)(?: steps=(\d+))?")


def fit(pairs):
    n = len(pairs)
    sx, sy = sum(t for t, _ in pairs), sum(m for _, m in pairs)
    sxx, sxy = sum(t * t for t, _ in pairs), sum(t * m for t, m in pairs)
    den = n * sxx - sx * sx
    if n < 3 or den == 0:
        return None, None
    b = (n * sxy - sx * sy) / den
    return (sy - b * sx) / n, b


def analyse(folder, skip):
    spoken, nonspoken = [], []
    for line in (Path(folder) / "server.log").read_text(encoding="utf-8", errors="replace").splitlines():
        m = SPOKEN.search(line)
        if m:
            spoken.append((int(m.group(3)), float(m.group(4))))
            continue
        m = NONSPOKEN.search(line)
        if m:
            nonspoken.append((int(m.group(3)), float(m.group(4)), int(m.group(5) or 0), int(m.group(2)) - int(m.group(1))))
    warm, measured = spoken[:skip], spoken[skip:]
    ns_warm, ns = nonspoken[:skip], nonspoken[skip:]
    a, b = fit(measured)
    groups = {}
    for t, m, s, d in ns:
        groups.setdefault((t, s, d), []).append(m)
    tok_per_unit = st.fmean(t for t, _ in measured) if measured else 0
    ns_median = st.median(m for _, m, _, _ in ns) if ns else 0
    return {"run": Path(folder).name, "spoken_segments": len(measured), "spoken_tokens_per_unit": round(tok_per_unit, 2),
            "decode_ms_per_token": round(b, 1) if b else None, "prefill_drain_ms": round(a) if a is not None else None,
            "non_spoken_ms_median": round(ns_median), "non_spoken_groups": [{"tokens": k[0], "steps": k[1], "n_past_delta": k[2], "median_ms": round(st.median(v)), "n": len(v)} for k, v in sorted(groups.items())],
            "per_unit_ms": {"prefill": round(a) if a is not None else None, "spoken_decode": round(b * tok_per_unit) if b else None,
                            "non_spoken_decode": round(ns_median)}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--skip", type=int, default=19, help="units of the warm-up session to leave out")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    rows = [analyse(f, args.skip) for f in args.folders]
    print("run | spoken segs | spoken tok/unit | decode ms/token | prefill drain ms | non-spoken median ms | per unit: prefill + spoken + non-spoken")
    for r in rows:
        p = r["per_unit_ms"]
        print(f"{r['run']} | {r['spoken_segments']} | {r['spoken_tokens_per_unit']} | {r['decode_ms_per_token']} | {r['prefill_drain_ms']} | {r['non_spoken_ms_median']} | "
              f"{p['prefill']} + {p['spoken_decode']} + {p['non_spoken_decode']} = {sum(v or 0 for v in p.values())}")
        for g in r["non_spoken_groups"]:
            print(f"    non-spoken tokens={g['tokens']} steps={g['steps']}: median {g['median_ms']} ms (n={g['n']})")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"method": __doc__, "rows": rows}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
