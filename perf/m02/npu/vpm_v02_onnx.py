"""V02 - export the PyTorch vision tower to ONNX (fixed shapes) and check it with ONNX Runtime on CPU.

    python perf/m02/npu/vpm_v02_onnx.py --engine <engine source tree> --gguf <vision F16 gguf> --out <dir> [--ref-strip <bin> --ref-pos <bin>]

Same tower and weights as V01 (tools/omni/convert/convert_o5_vit_coreml.py). The export is traced
with the legacy exporter on a deterministic input (the coreml_test synthetic image, or a dumped
strip/pos pair) and re-run in onnxruntime; the report carries the graph statistics the NPU partition
step needs (op histogram, parameter bytes) and the CPU-vs-PyTorch agreement.
"""
import argparse
import collections
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()
    import torch
    import onnx
    import onnxruntime as ort
    torch.set_num_threads(8)
    spec = importlib.util.spec_from_file_location("o5_vit_export", Path(args.engine) / "tools/omni/convert/convert_o5_vit_coreml.py")
    conv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conv)
    t, meta = conv.read_gguf(args.gguf)
    conv.set_geometry(meta)
    g = conv.GEOM
    model = conv.ViT(t).eval()
    n_patch, patch = g["grid"] * g["grid"], g["patch"]
    strip = conv.synth_strip(g["grid"] * patch, g["grid"] * patch, patch)
    pos = conv.pos_rows(t["v.position_embd.weight"], g["grid"], g["grid"]).reshape(1, n_patch, g["dim"])
    pixels = torch.from_numpy(strip).float()
    pos_t = torch.from_numpy(pos).float()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        ref = model(pixels, pos_t).numpy()
    np.save(out_dir / "torch_out.npy", ref)
    np.save(out_dir / "feed_pixels.npy", strip)      # the exact feeds, for V03/V04/V05
    np.save(out_dir / "feed_pos.npy", pos)
    onnx_path = out_dir / "vpm_o5_vit_f32.onnx"
    t0 = time.perf_counter()
    with torch.no_grad():
        torch.onnx.export(model, (pixels, pos_t), str(onnx_path), input_names=["pixels", "pos"], output_names=["embeddings"],
                          opset_version=args.opset, do_constant_folding=True, dynamo=False)
    export_s = time.perf_counter() - t0
    graph = onnx.load(str(onnx_path)).graph
    ops = collections.Counter(n.op_type for n in graph.node)
    params = sum(int(np.prod(i.dims)) for i in graph.initializer if len(i.dims))
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
    times = []
    for i in range(args.runs):
        t0 = time.perf_counter()
        out = sess.run(["embeddings"], {"pixels": strip, "pos": pos})[0]
        times.append((time.perf_counter() - t0) * 1000)
    a, b = ref.reshape(-1, ref.shape[-1]), out.reshape(-1, out.shape[-1])
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
    report = {"stage": "V02 ONNX export + onnxruntime CPU", "onnx": onnx_path.name, "onnx_bytes": onnx_path.stat().st_size, "opset": args.opset,
              "export_s": round(export_s, 1), "nodes": len(graph.node), "initializers": len(graph.initializer), "param_elements": params,
              "op_histogram": dict(ops.most_common()), "inputs": {"pixels": list(strip.shape), "pos": list(pos.shape)},
              "output": list(out.shape), "cpu_run_ms": [round(x, 1) for x in times], "cpu_median_ms": round(float(np.median(times)), 1),
              "cpu_vs_torch": {"cosine_min": float(cos.min()), "relative_l2": float(np.linalg.norm(out - ref) / np.linalg.norm(ref))},
              "torch_threads": 8}
    (out_dir / "v02_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    sys.exit(0 if cos.min() > 0.999 else 1)


if __name__ == "__main__":
    main()
