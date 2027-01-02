"""Independent recomputation of the Mac M5 Pro 48GB reference numbers from the raw per-frame
measurements of Anionex/mac-inference-recipes (pinned de75227), without reusing their code.

    python perf/m02/mac_recompute.py <measurements.json> [--json out.json] [--csv out.csv]

Percentiles are linear interpolation (numpy default, R type 7), the definition the Mac
aggregator uses (scoring.pct -> np.percentile) and the formal one for every M02 table.
Nothing here averages percentiles: every number comes from pooled raw frames or sessions.
Datasets (selected by the case fields, never by hand-picked session names):
  fc_all     every fc=true session (video and audio only)
  omni_fc    video tool duplex (fc=true, mode=omni) - the reference the mission compares against
  omni_plain video duplex without tools (fc=false, mode=omni)
  paired_fc  fc=true sessions that replay recorded input (source != live), video and audio
  paired_omni_fc  omni_fc without the live-camera session
"""
import argparse
import hashlib
import json
import statistics
from pathlib import Path

PIN = "de75227ca234417984d483b2accf7b99b9522481"
SRC = "https://github.com/Anionex/mac-inference-recipes/blob/" + PIN + "/models/minicpm-o-5.5/benchmarks/results/m5-pro-48gb/measurements.json"


def quantile(xs, q):
    """Linear interpolation between order statistics (numpy default, R type 7)."""
    xs = sorted(x for x in xs if isinstance(x, (int, float)) and x == x)
    if not xs:
        return None
    h = (len(xs) - 1) * q / 100.0
    lo = int(h)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (h - lo)


def dist(xs):
    xs = [x for x in xs if isinstance(x, (int, float)) and x == x]
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "mean": round(statistics.fmean(xs), 4), "p50": round(quantile(xs, 50), 4),
            "p90": round(quantile(xs, 90), 4), "p95": round(quantile(xs, 95), 4), "p99": round(quantile(xs, 99), 4),
            "min": round(min(xs), 4), "max": round(max(xs), 4)}


def pool(sessions):
    frames = [f for s in sessions for f in s["frames"]]
    turns = [t for s in sessions for t in s["audio_turns"]]
    out = {"sessions": len(sessions), "frames": len(frames), "video_frames": sum(1 for f in frames if f.get("vision_tokens")),
           "audio_frames": sum(1 for f in frames if not f.get("vision_tokens")),
           "commit_ms": dist(f.get("commit_ms") for f in frames), "decision_ms": dist(f.get("decision_ms") for f in frames),
           "vpm_ms": dist(f.get("vpm_ms") for f in frames), "apm_ms": dist(f.get("apm_ms") for f in frames),
           "spoken_ms": dist(f.get("spoken_ms") for f in frames), "non_spoken_ms": dist(f.get("non-spoken_ms") for f in frames),
           "prefill_ms": dist(f["prompt_sync_us"] / 1000.0 for f in frames if f.get("prompt_sync_us")),
           "first_sample_ms": dist(f.get("first_sample_ms") for f in frames),
           "unit_started_ms": dist(f.get("unit_started_ms") for f in frames),
           "native_wall_ms": dist(f.get("native_wall_ms") for f in frames),
           "queue_ms": dist(f.get("queue_ms") for f in frames),
           "first_pcm_ms": dist(t.get("first_ms") for t in turns),
           "vision_tokens": dist(f.get("vision_tokens") for f in frames if f.get("vision_tokens")),
           "input_tokens": dist(f.get("input_tokens") for f in frames),
           "prompt_sync_tokens": dist(f.get("prompt_sync_tokens") for f in frames if f.get("prompt_sync_tokens")),
           "prefill_tps_pooled": (lambda a, b: round(a / b, 3) if b else None)(
               sum(f.get("prompt_sync_tokens") or 0 for f in frames), sum(f.get("prompt_sync_us") or 0 for f in frames) / 1e6),
           "over_1s_frames": sum(1 for f in frames if (f.get("commit_ms") or 0) >= 1000),
           "deadline_miss": sum(1 for f in frames if f.get("deadline_miss"))}
    return out


def published(aggregates, summary):
    """What the Mac repo published, read from its CSVs, to cross-check the recomputation.
    decode/prefill tok/s and ttft are session summaries derived from native.log lines that are
    not in measurements.json: they are reported as published, never as recomputed."""
    import csv
    out = {"groups": {}, "decode_tps_note": "median over sessions of decode_tps = main-context (ctx=16384) single-token "
           "[model_perf] batches, tokens/us (stages.py tps('single')); not derivable from measurements.json"}
    if aggregates and aggregates.is_file():
        for row in csv.DictReader(aggregates.open(encoding="utf-8")):
            g = row.get("group") or row.get("")
            out["groups"][g] = {k: (float(v) if v not in ("", None) else None) for k, v in row.items()
                                if k not in ("group", "") and v not in ("True", "False", "") and _num(v)}
    if summary and summary.is_file():
        out["sessions"] = [{"key": r["key"], "mode": r.get("mode"), "fc": r.get("fc"), "ok": r.get("ok"), "timing_valid": r.get("metrics_complete"),
                            "decode_tps": _f(r.get("decode_tps")), "prefill_tps": _f(r.get("prefill_tps")), "ttft_ms": _f(r.get("ttft_ms")),
                            "init_ms": _f(r.get("init_ms")) if "init_ms" in r else None}
                           for r in csv.DictReader(summary.open(encoding="utf-8"))]
    return out


def _num(v):
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


def _f(v):
    return float(v) if _num(v) else None


def crosscheck(mine, pub):
    """Every recomputed number must equal the published aggregate (|diff| <= 0.0005 = their rounding)."""
    rows, bad = [], 0
    for group in ("fc", "omni_fc", "omni_plain", "paired_fc", "paired_omni_fc"):
        mine_key = {"fc": "fc_all"}.get(group, group)
        for metric, prefix in (("commit_ms", "commit"), ("decision_ms", "decision"), ("vpm_ms", "vpm"), ("apm_ms", "apm"),
                               ("prefill_ms", "prefill"), ("first_pcm_ms", "first_audio"), ("spoken_ms", "spoken"), ("non_spoken_ms", "non_spoken")):
            for q in ("p50", "p95", "p99"):
                a = mine[mine_key][metric].get(q)
                b = pub.get("groups", {}).get(group, {}).get(f"{prefix}_{q}_ms")
                ok = (a is None and b is None) or (a is not None and b is not None and abs(a - b) <= 0.0005)
                bad += not ok
                rows.append({"group": group, "metric": f"{prefix}_{q}_ms", "recomputed": a, "published": b, "match": ok})
    return rows, bad


def recompute(path, aggregates=None, summary=None):
    raw = path.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    sessions = data["sessions"]
    if isinstance(sessions, dict):
        sessions = list(sessions.values())
    fc = [s for s in sessions if s["case"].get("fc")]
    omni_fc = [s for s in fc if s["case"].get("mode") == "omni"]
    omni_plain = [s for s in sessions if not s["case"].get("fc") and s["case"].get("mode") == "omni"]
    paired_fc = [s for s in fc if s["case"].get("source") != "live"]
    paired_omni_fc = [s for s in omni_fc if s["case"].get("source") != "live"]
    pub = published(aggregates, summary)
    datasets = {k: pool(v) for k, v in (("fc_all", fc), ("omni_fc", omni_fc), ("omni_plain", omni_plain), ("paired_fc", paired_fc),
                                        ("paired_omni_fc", paired_omni_fc))}
    rows, bad = crosscheck(datasets, pub)
    med = lambda xs: (lambda v: round(statistics.median(v), 4) if v else None)([x for x in xs if x is not None])
    pub_decode = {g: med(s["decode_tps"] for s in pub.get("sessions", []) if _in(s, g)) for g in ("omni_fc", "omni_plain", "fc")} if pub.get("sessions") else {}
    return {"source": SRC, "source_sha256": hashlib.sha256(raw).hexdigest(), "pin": PIN, "quantile": "linear (numpy default, R type 7)",
            "engine_args": data.get("args"), "engine_env": data.get("env"),
            "hardware": {k: data.get("hardware", {}).get(k) for k in ("machdep.cpu.brand_string", "hw.memsize", "hw.physicalcpu", "hw.model")},
            "gpu": data.get("gpu"),
            "sessions": [{"key": s["case"]["key"], "mode": s["case"].get("mode"), "fc": bool(s["case"].get("fc")), "source": s["case"].get("source"),
                          "frames": len(s["frames"]), "video_frames": sum(1 for f in s["frames"] if f.get("vision_tokens")),
                          "input_sha256": s["case"].get("input_sha256"), "tokens_sha256": s.get("tokens_sha256")} for s in sessions],
            "datasets": datasets,
            "published_decode_tps_median": pub_decode, "published_decode_note": pub["decode_tps_note"],
            "crosscheck": {"rows": rows, "mismatches": bad, "compared": len(rows)}}


def _in(s, group):
    omni = s["mode"] == "omni"
    return {"omni_fc": s["fc"] == "True" and omni, "omni_plain": s["fc"] == "False" and omni, "fc": s["fc"] == "True"}[group]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("--aggregates", type=Path, help="published aggregates.csv of the same commit (cross-check)")
    parser.add_argument("--summary", type=Path, help="published summary.csv of the same commit (decode tok/s as published)")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    report = recompute(args.measurements, args.aggregates, args.summary)
    print(f"source sha256 {report['source_sha256']}  quantile={report['quantile']}")
    print("dataset | sessions | frames (video/audio) | commit P50/P95 | decision P50/P95 | VPM P50 | APM P50 | prefill P50/P95 | prefill tok/s | first PCM P50/P95 | vision tok P50 | spoken P50 | non-spoken P50")
    for name, d in report["datasets"].items():
        c, de, v, a, p, fp, vt, sp, ns = (d[k] for k in ("commit_ms", "decision_ms", "vpm_ms", "apm_ms", "prefill_ms", "first_pcm_ms", "vision_tokens", "spoken_ms", "non_spoken_ms"))
        print(f"{name} | {d['sessions']} | {d['frames']} ({d['video_frames']}/{d['audio_frames']}) | {c.get('p50')}/{c.get('p95')} | "
              f"{de.get('p50')}/{de.get('p95')} | {v.get('p50')} | {a.get('p50')} | {p.get('p50')}/{p.get('p95')} | {d['prefill_tps_pooled']} | "
              f"{fp.get('p50')}/{fp.get('p95')} | {vt.get('p50')} | {sp.get('p50')} | {ns.get('p50')}")
    if report["crosscheck"]["compared"]:
        print(f"cross-check vs published aggregates: {report['crosscheck']['compared'] - report['crosscheck']['mismatches']}/{report['crosscheck']['compared']} numbers match")
    if report["published_decode_tps_median"]:
        print("published decode tok/s (median of sessions, not recomputable from measurements.json):", report["published_decode_tps_median"])
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
