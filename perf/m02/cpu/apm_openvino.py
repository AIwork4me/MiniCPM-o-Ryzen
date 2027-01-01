"""APM (Whisper-large-v3 encoder + projector + pool of MiniCPM-o 5.5) on the Zen 5 CPU: ONNX Runtime
CPU (C02) and OpenVINO (C03 FP32, C04 BF16, C05 INT8 post-training quantisation, C06 mixed), for the
real per-unit geometry (104 mel frames -> 50 tokens -> 10 audio tokens) at several cache lengths.

    <venv-ov>/python perf/m02/cpu/apm_openvino.py --onnx <apm_stream_f32.onnx> --ref <ref_c0.npz> [--ref <ref_c500.npz> ...]
        --out <dir> [--threads 2,4,6,8,12,16] [--modes ort,ov_fp32,ov_bf16,ov_int8] [--runs 7]

LATENCY hint, one stream, asynchronous request, buffers reused between runs, model cache under --out.
Reference = the PyTorch FP32 output of apm_torch.py on the same inputs (cosine / relative L2 per
audio token). The engine's own HIP APM (C00) and GGML-CPU APM (C01, OMNI_APM_CPU=1) are measured by
the engine runner, not here. Correctness against the engine's real output needs an audio dump from an
attribution build (pending).
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np


def agree(a, b):
    a, b = a.reshape(-1, a.shape[-1]).astype(np.float64), b.reshape(-1, b.shape[-1]).astype(np.float64)
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
    return {"cosine_min": round(float(cos.min()), 6), "cosine_mean": round(float(cos.mean()), 6),
            "relative_l2": round(float(np.linalg.norm(a - b) / np.linalg.norm(b)), 6)}


def bench(run, feeds, runs, warm=2):
    for _ in range(warm):
        run(feeds)
    ts = []
    for _ in range(runs):
        t = time.perf_counter()
        out = run(feeds)
        ts.append((time.perf_counter() - t) * 1000)
    return ts, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--ref", type=Path, action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", default="2,4,6,8,12,16")
    ap.add_argument("--modes", default="ort,ov_fp32,ov_bf16")
    ap.add_argument("--runs", type=int, default=7)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    threads = [int(x) for x in args.threads.split(",")]
    modes = args.modes.split(",")
    refs = [np.load(p) for p in args.ref]
    report = {"stage": "APM on CPU (C02 ORT / C03-C06 OpenVINO)", "onnx": str(args.onnx), "runs": args.runs,
              "load_note": "host was loaded by a screensaver and a 12-job compile during this run: latencies are preliminary", "rows": []}
    if "ort" in modes:
        import onnxruntime as ort
        for n in threads:
            so = ort.SessionOptions(); so.intra_op_num_threads = n; so.inter_op_num_threads = 1; so.log_severity_level = 3
            t0 = time.perf_counter()
            sess = ort.InferenceSession(str(args.onnx), so, providers=["CPUExecutionProvider"])
            load_s = time.perf_counter() - t0
            for ref in refs:
                feeds = {"mel": ref["mel"], "past_k": ref["past_k"], "past_v": ref["past_v"], "pos": ref["pos"]}
                ts, outs = bench(lambda f: sess.run(None, f), feeds, args.runs)
                report["rows"].append({"mode": "ort_cpu", "threads": n, "cached": int(ref["cached"]), "load_s": round(load_s, 1),
                                       "ms": [round(x, 1) for x in ts], "median_ms": round(statistics.median(ts), 1), "agree": agree(outs[0], ref["out"])})
                print(json.dumps(report["rows"][-1]))
    import openvino as ov
    core = ov.Core()
    t0 = time.perf_counter()
    model = core.read_model(str(args.onnx))
    load_s = time.perf_counter() - t0
    for mode in [m for m in modes if m.startswith("ov_")]:
        prec = {"ov_fp32": "f32", "ov_bf16": "bf16", "ov_int8": "integer", "ov_mixed": "mixed"}.get(mode)
        if mode == "ov_int8":
            # post-training quantisation needs a calibration set; until that exists, skip with a note
            report["rows"].append({"mode": mode, "note": "INT8 needs a calibrated representative set (real mel chunks); pending"})
            continue
        for n in threads:
            cfg = {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_NUM_THREADS": n, "NUM_STREAMS": 1}
            if prec:
                cfg["INFERENCE_PRECISION_HINT"] = prec
            try:
                t0 = time.perf_counter()
                compiled = core.compile_model(model, "CPU", cfg)
                compile_s = time.perf_counter() - t0
            except Exception as exc:  # noqa: BLE001
                report["rows"].append({"mode": mode, "threads": n, "error": str(exc)[:200]})
                continue
            req = compiled.create_infer_request()
            for ref in refs:
                feeds = {"mel": ref["mel"], "past_k": ref["past_k"], "past_v": ref["past_v"], "pos": ref["pos"]}
                # asynchronous request with the same buffers each run: what a streaming client does
                req.start_async(feeds); req.wait()
                def run(f):
                    req.start_async(f); req.wait(); return req.get_output_tensor(0).data
                ts, outs = bench(run, feeds, args.runs)
                report["rows"].append({"mode": mode, "threads": n, "cached": int(ref["cached"]), "load_s": round(load_s, 1), "compile_s": round(compile_s, 1),
                                       "ms": [round(x, 1) for x in ts], "median_ms": round(statistics.median(ts), 1), "agree": agree(np.array(outs), ref["out"])})
                print(json.dumps(report["rows"][-1]))
    (args.out / "apm_cpu_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    best = min((r for r in report["rows"] if "median_ms" in r and r["cached"] == 0), key=lambda r: r["median_ms"], default=None)
    if best:
        print("best (cached 0):", best["mode"], best["threads"], "threads", best["median_ms"], "ms", best["agree"])


if __name__ == "__main__":
    main()
