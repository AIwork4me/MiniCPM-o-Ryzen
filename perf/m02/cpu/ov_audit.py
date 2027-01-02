"""OpenVINO-on-Ryzen audit: what the CPU plugin actually does on this AMD Zen 5 machine.

    python perf/m02/cpu/ov_audit.py [--json out.json] [--threads 0] [--runs 20]

OpenVINO's supported-platform list names Intel CPUs only; whether the CPU plugin works on AMD must be
shown, not assumed. The audit builds a small f32 graph with the op mix of an audio encoder (1-D Conv,
ReLU, LayerNorm, GELU, MatMul, Softmax), queries the CPU plugin, compiles it, reports the execution
device(s) and runtime precisions the compiled model resolved to, the device properties, and the
per-inference wall time. The timing is a smoke value only; the C00-C06 comparison needs an idle
machine and the real APM graph.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path


def build_model(np, ops, ov):
    x = ops.parameter([1, 80, 96], np.float32, name="mel")           # [N, mel_bins, time]
    w1 = ops.constant((np.random.rand(256, 80, 3).astype(np.float32) - 0.5) * 0.1)
    h = ops.convolution(x, w1, strides=[1], pads_begin=[1], pads_end=[1], dilations=[1], auto_pad="SAME_UPPER")
    h = ops.relu(h)                                                  # [1,256,96]
    mean = ops.reduce_mean(h, ops.constant([1], dtype=np.int64), keep_dims=True)
    var = ops.reduce_mean(ops.power(ops.subtract(h, mean), ops.constant(np.array(2.0, np.float32))), ops.constant([1], dtype=np.int64), keep_dims=True)
    ln = ops.divide(ops.subtract(h, mean), ops.sqrt(ops.add(var, ops.constant(np.array(1e-5, np.float32)))))
    g = ops.gelu(ln, "erf")
    g_t = ops.transpose(g, ops.constant(np.array([0, 2, 1], np.int64)))             # [1,96,256]
    mm = ops.matmul(g_t, ops.constant((np.random.rand(2048, 256).astype(np.float32) - 0.5) * 0.05), transpose_a=False, transpose_b=True)  # [1,96,2048]
    y = ops.softmax(ops.reduce_mean(mm, ops.constant([1], dtype=np.int64), keep_dims=True), axis=-1)
    return ov.Model([y], [x])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--threads", type=int, default=0, help="INFERENCE_NUM_THREADS (0 = OpenVINO default)")
    parser.add_argument("--runs", type=int, default=20)
    args = parser.parse_args()
    try:
        import numpy as np
        import openvino as ov
        from openvino import Core, opset13 as ops
    except ImportError as exc:
        sys.exit("private venv missing openvino: " + str(exc))
    core = Core()
    out = {"openvino": ov.__version__, "python": sys.version.split()[0], "available_devices": core.get_available_devices()}
    if "CPU" not in out["available_devices"]:
        out["verdict"] = "BLOCKED: no CPU device"
        print(json.dumps(out, ensure_ascii=False, indent=1))
        return
    supported = [str(p) for p in core.get_property("CPU", "SUPPORTED_PROPERTIES")]
    out["cpu_supported_properties"] = supported
    wanted = ["FULL_DEVICE_NAME", "DEVICE_ARCHITECTURE", "DEVICE_TYPE", "DEVICE_GOPS", "DEVICE_MEM_SIZE", "OPTIMIZATION_CAPACITY",
              "INFERENCE_NUM_THREADS", "INFERENCE_PRECISION_HINT", "PERFORMANCE_HINT", "NUM_STREAMS", "AFFINITY",
              "EXECUTION_MODE", "ENABLE_CPU_PINNING", "ENABLE_HYPER_THREADING"]
    out["cpu_properties"] = {k: str(core.get_property("CPU", k))[:240] for k in wanted if k in supported}
    model = build_model(np, ops, ov)
    placement = core.query_model(model, "CPU")
    out["query_model_devices"] = sorted(set(placement.values()))
    out["query_model_ops"] = sorted({n.get_type_name() for n in model.get_ordered_ops()})
    cfg = {"PERF_COUNT": "YES"}
    if args.threads:
        cfg["INFERENCE_NUM_THREADS"] = str(args.threads)
    t = time.perf_counter()
    compiled = core.compile_model(model, "CPU", cfg)
    out["compile_s"] = round(time.perf_counter() - t, 3)
    rt = compiled.get_runtime_model()
    ops_rt = rt.get_ordered_ops()
    def rti(node, key):
        try:
            v = node.get_rt_info()[key]
            return str(v.value) if hasattr(v, "value") else str(v)
        except (KeyError, TypeError, RuntimeError, AttributeError):
            return "?"
    out["execution_devices"] = sorted({rti(n, "execDevice") for n in ops_rt})
    out["runtime_precisions"] = sorted({rti(n, "runtimePrecision") for n in ops_rt})
    out["runtime_layer_types"] = sorted({n.get_type_name() for n in ops_rt})
    infer = compiled.create_infer_request()
    mel = np.random.rand(1, 80, 96).astype(np.float32)
    infer.infer({0: mel})
    times = []
    for _ in range(args.runs):
        t = time.perf_counter()
        infer.infer({0: mel})
        times.append((time.perf_counter() - t) * 1000)
    times.sort()
    out["infer_ms"] = {"n": len(times), "median": round(statistics.median(times), 3), "min": round(times[0], 3),
                       "p95": round(times[int(0.95 * (len(times) - 1))], 3)}
    profiling = infer.get_profiling_info()  # needs PERF_COUNT=YES
    rows = sorted([(p.real_time.total_seconds() * 1000, p.node_name[:40], p.exec_type[:40], p.node_type) for p in profiling], reverse=True)
    out["profiling_info"] = [{"real_ms": round(r[0], 3), "node": r[1], "exec_type": r[2], "type": r[3]} for r in rows[:12]]
    out["profiling_total_ms"] = round(sum(r[0] for r in rows), 3)
    out["verdict"] = "PASS: CPU plugin queried, compiled and ran on this AMD CPU"
    text = json.dumps(out, ensure_ascii=False, indent=1, default=str)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
