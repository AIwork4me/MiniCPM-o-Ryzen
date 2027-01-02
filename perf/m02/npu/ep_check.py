"""VitisAI EP partition check: does a model actually run on the NPU, or fall back to CPU?

    python perf/m02/npu/ep_check.py --model <model.onnx> [--work .local/m02/npu] [--target X2]

A session creation succeeding (quicktest) proves nothing about where operators ran. This sets the
EP's partition report (XLNX_ONNX_EP_REPORT_FILE), runs the model once and prints which subgraphs the
EP assigned to the NPU, which stayed on CPU, and the wall time of first (compile) vs cached run.
Read-only for the system; the EP writes its cache under --work.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--work", type=Path, default=Path(".local/m02/npu"))
    parser.add_argument("--target", default="X2", help="X1 (PHX/HPT) or X2 (STX/KRK)")
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    args.work = args.work.resolve()  # the EP writes its cache/report with plain std::ofstream: absolute paths only
    args.work.mkdir(parents=True, exist_ok=True)
    report = args.work / "ep_report.txt"
    cache = args.work / "cache"
    cache.mkdir(exist_ok=True)
    os.environ["XLNX_ONNX_EP_REPORT_FILE"] = str(report)
    os.environ["XLNX_ONNX_EP_CACHE_DIR"] = str(cache)
    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError as exc:
        sys.exit("private venv missing onnxruntime-vitisai: " + str(exc))
    options = ort.SessionOptions()
    options.log_severity_level = 2
    so = {"target": args.target, "cache_dir": str(cache), "enable_cache_file_io_in_mem": 1}
    t = time.perf_counter()
    session = ort.InferenceSession(str(args.model), sess_options=options, providers=["VitisAIExecutionProvider", "CPUExecutionProvider"],
                                   provider_options=[so, {}])
    compile_s = time.perf_counter() - t
    name = session.get_inputs()[0].name
    shape = [d if isinstance(d, int) else 1 for d in session.get_inputs()[0].shape]
    data = {name: np.random.rand(*shape).astype(np.float32)}
    times = []
    for _ in range(args.runs):
        t = time.perf_counter()
        session.run(None, data)
        times.append(round((time.perf_counter() - t) * 1000, 2))
    out = {"model": args.model.name, "providers": session.get_providers(), "target": args.target, "session_create_s": round(compile_s, 2),
           "run_ms": times, "input": name, "shape": shape, "report": None}
    out["report"] = partition_summary(report) if report.is_file() else None
    (args.work / "ep_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


def partition_summary(report):
    """deviceStat (nodes per device) and the op types left on CPU, from the EP's partition report."""
    import collections
    text = report.read_text(encoding="utf-8", errors="replace")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {"parse_error": text[:300]}
    summary = {"devices": {d["name"]: d.get("nodeNum") for d in data.get("deviceStat", [])}}
    cpu = collections.Counter(n.get("opType") for n in data.get("nodeStat", []) if n.get("device") == "CPU")
    npu_types = sorted({n.get("opType") for n in data.get("nodeStat", []) if n.get("device") == "NPU"})
    summary["cpu_fallback_nodes"] = dict(cpu)
    summary["npu_op_types"] = npu_types
    return summary


if __name__ == "__main__":
    main()
