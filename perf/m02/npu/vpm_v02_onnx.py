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
    ap.add_argument("--dtype", default="f32", choices=("f32", "f16"))
    ap.add_argument("--split", type=int, default=0, help="split the tower before this block index into two ONNX files (the VitisAI EP compiler cannot serialise a graph over 2 GB; each half is ~1.1 GB in FP32)")
    args = ap.parse_args()
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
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
        ref = model(pixels, pos_t).float().numpy()   # the FP32 reference, whatever the export dtype
    np.save(out_dir / "torch_out.npy", ref)
    np.save(out_dir / "feed_pixels.npy", strip)      # the exact feeds, for V03/V04/V05
    np.save(out_dir / "feed_pos.npy", pos)
    if args.dtype == "f16":
        # the exporter's tower keeps its weights as plain tensor attributes, not Parameters: half() them all
        for m in model.modules():
            for k, v in list(vars(m).items()):
                if torch.is_tensor(v) and v.dtype == torch.float32:
                    setattr(m, k, v.half())
        pixels, pos_t = pixels.half(), pos_t.half()
    onnx_path = out_dir / f"vpm_o5_vit_{args.dtype}.onnx"
    t0 = time.perf_counter()
    if args.split:
        # Two traced halves that share the tower's modules: A = patch embed + pos + blocks [0, split),
        # B = blocks [split, end) + post LN + final merger. Same math as ViT.forward.
        split = args.split

        class PartA(nn.Module):
            """patch embed + pos + blocks [0, insert] + in-tower merger + blocks (insert, split)"""
            def __init__(self, vit):
                super().__init__()
                self.vit = vit

            def forward(self, pixels, pos):
                v = self.vit
                g, patch, eps = v.grid, conv.GEOM["patch"], conv.GEOM["eps"]
                n_patch = g * g
                x = pixels.reshape(1, 3, patch, n_patch, patch).permute(0, 3, 1, 2, 4).reshape(1, n_patch, 3 * patch * patch)
                x = F.linear(x, v.pe_w, v.pe_b) + pos.to(pixels.dtype)
                for i in range(v.insert + 1):
                    x = v.layers[i](x, n_patch, i)
                h = F.layer_norm(x, (v.dim,), v.m_ln_w, v.m_ln_b, eps)
                x = x + v.window_attn(h)
                x = v.downsample_mlp(x, g, v.m_ds_ln_w, v.m_ds_ln_b, v.m_up_w, v.m_up_b, v.m_dn_w, v.m_dn_b,
                                     lambda t: F.gelu(t, approximate="tanh"), with_mean=True)
                for i in range(v.insert + 1, split):
                    x = v.layers[i](x, n_patch // 4, i)
                return x

        class PartB(nn.Module):
            """blocks [split, end) + post LN + final merger into the LLM space"""
            def __init__(self, vit):
                super().__init__()
                self.vit = vit

            def forward(self, x):
                v = self.vit
                n_patch = v.grid * v.grid
                for i in range(split, len(v.layers)):
                    x = v.layers[i](x, n_patch // 4, i)
                x = F.layer_norm(x, (v.dim,), v.post_ln_w, v.post_ln_b, conv.GEOM["eps"])
                return v.downsample_mlp(x, v.grid // 2, v.mm_ln_w, v.mm_ln_b, v.mm_up_w, v.mm_up_b, v.mm_dn_w, v.mm_dn_b,
                                        lambda t: F.gelu(t), with_mean=False)

        if split <= conv.GEOM["insert"] + 1:
            raise SystemExit("split must be after the in-tower merger (block index > insert+1)")
        with torch.no_grad():
            torch.onnx.export(PartA(model), (pixels, pos_t), str(out_dir / f"vpm_o5_vit_{args.dtype}_A.onnx"), input_names=["pixels", "pos"],
                              output_names=["hidden"], opset_version=args.opset, do_constant_folding=True, dynamo=False)
            hidden = PartA(model)(pixels, pos_t)
            torch.onnx.export(PartB(model), (hidden,), str(out_dir / f"vpm_o5_vit_{args.dtype}_B.onnx"), input_names=["hidden"],
                              output_names=["embeddings"], opset_version=args.opset, do_constant_folding=True, dynamo=False)
        export_s = time.perf_counter() - t0
        chained = PartB(model)(PartA(model)(pixels, pos_t)).float().numpy()
        cos = (chained.reshape(-1, chained.shape[-1]) * ref.reshape(-1, ref.shape[-1])).sum(1) / (
            np.linalg.norm(chained.reshape(-1, chained.shape[-1]), axis=1) * np.linalg.norm(ref.reshape(-1, ref.shape[-1]), axis=1) + 1e-12)
        print(json.dumps({"stage": "V02 split export", "split": split, "export_s": round(export_s, 1), "A_vs_full_cosine_min": float(cos.min()),
                          "A_bytes": (out_dir / f"vpm_o5_vit_{args.dtype}_A.onnx").stat().st_size,
                          "B_bytes": (out_dir / f"vpm_o5_vit_{args.dtype}_B.onnx").stat().st_size,
                          "hidden": list(hidden.shape)}, ensure_ascii=False))
        return 0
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
        out = sess.run(["embeddings"], {"pixels": strip.astype(np.float16) if args.dtype == "f16" else strip,
                                     "pos": pos.astype(np.float16) if args.dtype == "f16" else pos})[0].astype(np.float32)
        times.append((time.perf_counter() - t0) * 1000)
    a, b = ref.reshape(-1, ref.shape[-1]), out.reshape(-1, out.shape[-1])
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
    report = {"stage": "V02 ONNX export + onnxruntime CPU", "dtype": args.dtype, "onnx": onnx_path.name, "onnx_bytes": onnx_path.stat().st_size, "opset": args.opset,
              "export_s": round(export_s, 1), "nodes": len(graph.node), "initializers": len(graph.initializer), "param_elements": params,
              "op_histogram": dict(ops.most_common()), "inputs": {"pixels": list(strip.shape), "pos": list(pos.shape)},
              "output": list(out.shape), "cpu_run_ms": [round(x, 1) for x in times], "cpu_median_ms": round(float(np.median(times)), 1),
              "cpu_vs_torch": {"cosine_min": float(cos.min()), "relative_l2": float(np.linalg.norm(out - ref) / np.linalg.norm(ref))},
              "torch_threads": 8}
    (out_dir / f"v02_report_{args.dtype}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    sys.exit(0 if cos.min() > 0.999 else 1)


if __name__ == "__main__":
    main()
