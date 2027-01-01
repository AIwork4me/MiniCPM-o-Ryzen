"""V01 - the MiniCPM-o 5.5 vision tower in PyTorch FP32, weights read straight from the vision GGUF,
checked against the HIP engine's own output for a real frame (V00).

    python perf/m02/npu/vpm_v01_torch.py --engine <engine source tree> --gguf <vision F16 gguf> --dump <V00 dump dir> --out <dir> [--snap-dir <dir>]

V00 comes from an attribution build (perf/m02/patches/vision-dump.patch): with OMNI_VISION_DUMP_DIR set
the packed vision encoder writes packed<N>_inp_raw / packed<N>_positions / packed<N>_embeddings
(raw f32/i32 + .meta with ne[]) for the first frames. This script reuses the tower definition and
the GGUF reader of the engine's own exporter (tools/omni/convert/convert_o5_vit_coreml.py), feeds it
the engine's pixels and position rows and compares the 64 embeddings with the engine's:
cosine similarity per token, relative L2, max abs difference, and optionally per-stage snapshots.
"""
import argparse
import importlib.util
import json
import struct
import sys
from pathlib import Path

import numpy as np


def load_converter(engine):
    path = Path(engine) / "tools" / "omni" / "convert" / "convert_o5_vit_coreml.py"
    spec = importlib.util.spec_from_file_location("o5_vit_export", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_dump(dump_dir, seq, tag, dtype):
    base = Path(dump_dir) / f"packed{seq}_{tag}"
    meta = base.with_suffix(".meta").read_text(encoding="utf-8").split()
    raw = np.fromfile(base.with_suffix(".bin"), dtype=dtype)
    ne = [int(v) for v in meta[2:6]]
    return raw, ne, meta[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", required=True, help="engine source tree (tools/omni/convert/convert_o5_vit_coreml.py)")
    ap.add_argument("--gguf", required=True, help="MiniCPM-o-5_5-vision-F16.gguf")
    ap.add_argument("--dump", required=True, help="OMNI_VISION_DUMP_DIR of an attribution run")
    ap.add_argument("--seq", type=int, default=0, help="which dumped frame")
    ap.add_argument("--out", required=True)
    ap.add_argument("--snap-dir", help="write per-stage tensors here (names as in the exporter)")
    args = ap.parse_args()
    import torch
    torch.set_num_threads(8)
    conv = load_converter(args.engine)
    if args.snap_dir:
        conv.SNAP_DIR = args.snap_dir
    t, meta = conv.read_gguf(args.gguf)
    conv.set_geometry(meta)
    g = conv.GEOM
    model = conv.ViT(t).eval()
    n_patch = g["grid"] * g["grid"]
    patch = g["patch"]

    px, ne_px, _ = read_dump(args.dump, args.seq, "inp_raw", np.float32)
    pos_idx, ne_pos, _ = read_dump(args.dump, args.seq, "positions", np.int32)
    emb, ne_emb, _ = read_dump(args.dump, args.seq, "embeddings", np.float32)
    print(f"dump: inp_raw ne={ne_px} ({px.size} elems), positions ne={ne_pos}, embeddings ne={ne_emb} ({emb.size} elems)")
    # ggml ne[0] is the fastest axis. The packed graph's inp_raw is [n_patch*14, 14, 3] (x = patch*14+pj,
    # then patch row, then channel), which is exactly the strip layout the exporter's forward() reshapes.
    if ne_px[1:3] == [patch, 3] and ne_px[0] == n_patch * patch:
        strip = px.reshape(1, 3, patch, n_patch * patch)
    elif ne_px[0] == 3 * patch * patch:
        strip = np.ascontiguousarray(px.reshape(n_patch, 3, patch, patch).transpose(1, 2, 0, 3)[None])
    else:
        raise SystemExit(f"inp_raw layout {ne_px} is not the packed strip")
    table = t["v.position_embd.weight"]                     # [rows, dim] in torch (reversed ne) order
    pos = table[pos_idx.reshape(-1)].reshape(1, n_patch, g["dim"]).astype(np.float32)
    inp = (torch.from_numpy(strip).float(), torch.from_numpy(pos).float())
    with torch.no_grad():
        out = model(*inp)
    mine = out.numpy().reshape(-1)
    ref = emb.reshape(-1)
    n = min(mine.size, ref.size)
    mine, ref = mine[:n], ref[:n]
    tokens = n // int(model.mm_dn_w.shape[0])
    dim = n // tokens
    a, b = mine.reshape(tokens, dim), ref.reshape(tokens, dim)
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
    rel_l2 = np.linalg.norm(mine - ref) / (np.linalg.norm(ref) + 1e-12)
    report = {"stage": "V01 PyTorch FP32 from GGUF", "gguf": Path(args.gguf).name, "frame": args.seq, "tokens": tokens, "dim": dim,
              "inp_raw_ne": ne_px, "positions_ne": ne_pos, "embeddings_ne": ne_emb,
              "cosine_min": float(cos.min()), "cosine_mean": float(cos.mean()), "relative_l2": float(rel_l2),
              "max_abs_diff": float(np.abs(mine - ref).max()), "ref_absmax": float(np.abs(ref).max()),
              "fp32_vs_engine_f16": "the HIP tower runs the GGUF's F16 weights through F16/F32 kernels; small differences are expected"}
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "v01_torch.npy", out.numpy())
    (out_dir / "v01_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if args.snap_dir:
        for k, v in conv.SNAP.items():
            np.ascontiguousarray(v.reshape(-1, v.shape[-1])).tofile(Path(args.snap_dir) / f"{k}.bin")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    sys.exit(0 if cos.min() > 0.99 else 1)


if __name__ == "__main__":
    main()
