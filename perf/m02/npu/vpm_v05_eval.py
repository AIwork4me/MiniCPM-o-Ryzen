"""V04 / V05 - a Quark-quantised vision tower on the XDNA 2 NPU: EP partition, latency, and agreement
with the PyTorch FP32 references on held-out real frames.

    <vcvars64 or with Ryzen AI env> <venv-vpm>/python perf/m02/npu/vpm_v05_eval.py --onnx <quantized.onnx>
        --test <calib/test.npz> --work <dir> [--runs 20] [--label XINT8]

Uses vpm_v03_npu.partition_summary for the EP report and the same session options as V03.
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--label", default="quantized")
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location("v03", Path(__file__).with_name("vpm_v03_npu.py"))
    v03 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v03)
    args.work = args.work.resolve()
    args.work.mkdir(parents=True, exist_ok=True)
    cache = args.work / "cache"
    cache.mkdir(exist_ok=True)
    os.environ["XLNX_ONNX_EP_REPORT_FILE"] = str(args.work / "ep_report.txt")
    os.environ["XLNX_ONNX_EP_CACHE_DIR"] = str(cache)
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.log_severity_level = 2
    options.intra_op_num_threads = args.threads
    so = {"target": "X2", "cache_dir": str(cache), "enable_cache_file_io_in_mem": 1}
    t = time.perf_counter()
    session = ort.InferenceSession(str(args.onnx), sess_options=options, providers=["VitisAIExecutionProvider", "CPUExecutionProvider"],
                                   provider_options=[so, {}])
    compile_s = time.perf_counter() - t
    data = np.load(args.test)
    pixels, pos, ref = data["pixels"], data["pos"], data["out"]
    outs, times = [], []
    for i in range(len(pixels)):
        t = time.perf_counter()
        outs.append(session.run(["embeddings"], {"pixels": pixels[i:i + 1], "pos": pos[i:i + 1]})[0].astype(np.float32))
        times.append(round((time.perf_counter() - t) * 1000, 1))
    # sustained latency on one frame (the NPU time is what matters; the host may be loaded)
    lat = []
    for _ in range(args.runs):
        t = time.perf_counter()
        session.run(["embeddings"], {"pixels": pixels[:1], "pos": pos[:1]})
        lat.append((time.perf_counter() - t) * 1000)
    per_frame = []
    for i, o in enumerate(outs):
        a, b = o.reshape(-1, o.shape[-1]).astype(np.float64), ref[i].reshape(-1, ref[i].shape[-1]).astype(np.float64)
        cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
        per_frame.append({"frame": int(data["index"][i]), "cosine_min": round(float(cos.min()), 5), "cosine_mean": round(float(cos.mean()), 5),
                          "relative_l2": round(float(np.linalg.norm(a - b) / np.linalg.norm(b)), 5)})
    report = {"stage": args.label + " vision tower on the NPU", "model": args.onnx.name, "model_mb": round(args.onnx.stat().st_size / 1e6),
              "files": sorted(p.name for p in args.work.parent.glob(args.onnx.name + "*"))[:3],
              "session_create_s": round(compile_s, 1), "first_pass_ms": times,
              "latency_ms": [round(x, 1) for x in lat], "latency_median_ms": round(float(np.median(lat[1:])), 2),
              "latency_p95_ms": round(float(np.percentile(lat[1:], 95)), 2),
              "vs_pytorch_fp32": per_frame,
              "partition": v03.partition_summary(args.work / "ep_report.txt") if (args.work / "ep_report.txt").is_file() else None,
              "load_note": "host may be loaded by a screensaver / other jobs; latency is preliminary"}
    (args.work / f"v05_{args.label}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("latency_ms",)}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
