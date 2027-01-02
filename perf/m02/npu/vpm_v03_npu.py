"""V03 - the vision tower ONNX on the XDNA 2 NPU through VitisAIExecutionProvider, checked against V02.

    python perf/m02/npu/vpm_v03_npu.py --onnx <vpm_o5_vit_f32.onnx> --work <dir> [--target X2] [--runs 20] [--threads 8]

Writes the EP partition report (which nodes went to the NPU, which fell back to the CPU), the
session creation (compile) time, per-run latency, and the agreement with the onnxruntime CPU output
on the same deterministic input. Needs RYZEN_AI_INSTALLATION_PATH and the xrt / deployment dirs on
PATH (see perf/m02/README-NPU.md); the venv is .local/m02/venv-vpm.
"""
import argparse
import collections
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def partition_summary(report):
    text = report.read_text(encoding="utf-8", errors="replace")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {"parse_error": text[:300]}
    nodes = data.get("nodeStat", [])
    cpu = collections.Counter(n.get("opType") for n in nodes if n.get("device") == "CPU")
    npu = collections.Counter(n.get("opType") for n in nodes if n.get("device") == "NPU")
    subgraphs = data.get("subgraphNum") or data.get("subgraphStat")
    return {"devices": {d["name"]: d.get("nodeNum") for d in data.get("deviceStat", [])}, "cpu_fallback_nodes": dict(cpu),
            "npu_nodes": dict(npu), "npu_op_types": sorted(npu), "cpu_op_types": sorted(cpu), "subgraphs": subgraphs}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", type=Path, help="one ONNX file, or with --onnx-b the first half of a split model")
    ap.add_argument("--onnx-b", type=Path, help="second half of a split model (the EP compiler cannot serialise a graph over 2 GB)")
    ap.add_argument("--work", type=Path, default=Path(".local/m02/npu/v03"))
    ap.add_argument("--ref", type=Path, help="V02 report dir (feed_pixels.npy / feed_pos.npy / torch_out.npy)")
    ap.add_argument("--target", default="X2")
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--precision", default="float32", help="label only: the EP decides the NPU math precision")
    args = ap.parse_args()
    if not args.onnx:
        raise SystemExit("--onnx is required")
    args.work = args.work.resolve()
    args.work.mkdir(parents=True, exist_ok=True)
    report = args.work / "ep_report.txt"
    cache = args.work / "cache"
    cache.mkdir(exist_ok=True)
    os.environ["XLNX_ONNX_EP_REPORT_FILE"] = str(report)
    os.environ["XLNX_ONNX_EP_CACHE_DIR"] = str(cache)
    import onnxruntime as ort
    so = {"target": args.target, "cache_dir": str(cache), "enable_cache_file_io_in_mem": 1}
    options = ort.SessionOptions()
    options.log_severity_level = 2
    options.intra_op_num_threads = args.threads
    parts = [args.onnx] + ([args.onnx_b] if args.onnx_b else [])
    sessions, compile_s = [], []
    for i, part in enumerate(parts):
        if len(parts) == 2:
            os.environ["XLNX_ONNX_EP_REPORT_FILE"] = str(args.work / f"ep_report_{'AB'[i]}.txt")
        t = time.perf_counter()
        sess = ort.InferenceSession(str(part), sess_options=options, providers=["VitisAIExecutionProvider", "CPUExecutionProvider"],
                                    provider_options=[so, {}])
        compile_s.append(round(time.perf_counter() - t, 2))
        sessions.append(sess)
    # the deterministic coreml_test strip and its position rows, exactly as V02 built them
    ref_dir = args.ref or args.onnx.parent
    strip, pos = np.load(ref_dir / "feed_pixels.npy"), np.load(ref_dir / "feed_pos.npy")
    feeds = {"pixels": strip, "pos": pos}
    times, times_b = [], []
    out_npu = None
    for i in range(args.runs):
        t = time.perf_counter()
        hidden = feeds
        for j, sess in enumerate(sessions):
            out_npu = sess.run(None, hidden)[0]
            if j + 1 < len(sessions):
                hidden = {"hidden": out_npu}
                times_b.append(round((time.perf_counter() - t) * 1000, 2))
        times.append(round((time.perf_counter() - t) * 1000, 2))
    if len(sessions) == 2:
        times_a = [round(x, 2) for x in times_b]
        times_b = [round(e - a, 2) for e, a in zip(times, times_b)]
    else:
        times_a = times
    ref_dir = args.ref or args.onnx.parent
    out_cpu = np.load(ref_dir / "torch_out.npy")
    if len(sessions) == 1:
        cpu = ort.InferenceSession(str(args.onnx), sess_options=options, providers=["CPUExecutionProvider"])
        out_cpu = cpu.run(["embeddings"], feeds)[0]
    a, b = out_npu.reshape(-1, out_npu.shape[-1]).astype(np.float64), out_cpu.reshape(-1, out_cpu.shape[-1]).astype(np.float64)
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
    out = {"stage": "V03 NPU (VitisAIExecutionProvider, " + args.precision + ")", "model": args.onnx.name + (" + " + args.onnx_b.name if args.onnx_b else ""),
           "target": args.target, "providers": sessions[0].get_providers(), "session_create_s": compile_s, "run_ms": times,
           "run_ms_part_a": times_a, "run_ms_part_b": times_b,
           "median_ms": round(float(np.median(times[1:] or times)), 2), "p95_ms": round(float(np.percentile(times[1:] or times, 95)), 2),
           "npu_vs_ort_cpu": {"cosine_min": float(cos.min()), "cosine_mean": float(cos.mean()),
                              "relative_l2": float(np.linalg.norm(a - b) / np.linalg.norm(b)), "max_abs_diff": float(np.abs(a - b).max())},
           "partition": ({k: partition_summary(args.work / f"ep_report_{k}.txt") for k in ("A", "B") if (args.work / f"ep_report_{k}.txt").is_file()}
                         if len(sessions) == 2 else (partition_summary(report) if report.is_file() else None)), "cpu_threads": args.threads,
           "note": "latency measured while the host may be loaded (screensaver); attribution/latency splits come with the sustained harness"}
    (args.work / "v03_report.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
