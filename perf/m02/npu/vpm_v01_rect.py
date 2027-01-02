"""V01 for the real rectangular tile - the engine's own packed pixels / positions / embeddings of a
504x392 frame (V00 dump) replayed through the PyTorch tower of perf/m02/npu/vpm_tower.py, and through
an ONNX model when given. Both position variants are tried (the engine's dumped indices and the
tower's own bucket rows), so a low cosine names which input or which stage disagrees.

    python perf/m02/npu/vpm_v01_rect.py --engine <engine source tree> --gguf <vision F16 gguf> --dump <OMNI_VISION_DUMP_DIR>
        [--seq 0] [--grid 28x36] [--onnx <model.onnx>] [--stages <dump dir of an Omni_DEBUG_GRAPH=1 run>] [--out <dir>]

The grid is rows x columns of the tile: the engine's 504x392 overview is 28 rows x 36 columns.
V00 dumps must come from a run with OMNI_VISION_PREPROCESS=cpu: with the device preprocess the packed
graph input does not read back as the strip after the compute (2027-01-02: that read-back gave cosine
0.37 against the engine while the same pixels from the CPU preprocess give 0.998 at every stage).
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_dump(dump_dir, seq, tag, dtype):
    base = Path(dump_dir) / f"packed{seq}_{tag}"
    meta = base.with_suffix(".meta").read_text(encoding="utf-8").split()
    raw = np.fromfile(base.with_suffix(".bin"), dtype=dtype)
    ne = [int(v) for v in meta[2:6]]
    return raw, ne, meta[0]


def agree(a, b):
    a, b = a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1])
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
    return {"tokens": int(n), "cosine_min": round(float(cos.min()), 6), "cosine_mean": round(float(cos.mean()), 6),
            "relative_l2": round(float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12)), 6), "ref_absmax": round(float(np.abs(b).max()), 6)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", required=True, help="engine source tree (tools/omni/convert/convert_o5_vit_coreml.py)")
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--dump", required=True, help="OMNI_VISION_DUMP_DIR of an attribution build")
    ap.add_argument("--seq", type=int, default=0)
    ap.add_argument("--grid", default="28x36", help="tile grid as rows x columns")
    ap.add_argument("--onnx", type=Path)
    ap.add_argument("--stages", type=Path,
                    help="Omni_DEBUG_GRAPH=1 + OMNI_VISION_DUMP_DIR dump of the engine (pos_embed, layer_out_<i>, vit_merger_*, "
                         "post_ln, merger_out): the tower's intermediates are compared with each to name the first stage that differs")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(8)
    tower_mod = load("vpm_tower", Path(__file__).with_name("vpm_tower.py"))
    conv = tower_mod.load_exporter(args.engine)
    t, meta = conv.read_gguf(args.gguf)
    tower_mod.set_geometry(meta)
    g = tower_mod.GEOM
    gh, gw = (int(v) for v in args.grid.lower().split("x"))
    model, _ = tower_mod.build(torch, t, gh, gw)
    model.eval()
    c, patch, eps = g["dim"], g["patch"], g["eps"]

    px, ne_px, _ = read_dump(args.dump, args.seq, "inp_raw", np.float32)
    pos_idx, ne_pos, _ = read_dump(args.dump, args.seq, "positions", np.int32)
    emb, ne_emb, _ = read_dump(args.dump, args.seq, "embeddings", np.float32)
    emb = emb.reshape(-1, ne_emb[0])   # ggml ne[0] is the fastest axis: [tokens][dim]
    print(f"dump: inp_raw ne={ne_px} ({px.size} elems), positions ne={ne_pos}, embeddings ne={ne_emb} ({emb.size} elems)")
    if ne_px[1:3] != [patch, 3]:
        raise SystemExit(f"inp_raw layout {ne_px} is not the packed strip")
    strip = px.reshape(1, 3, patch, -1)
    n = strip.shape[-1] // patch
    if n != gh * gw or pos_idx.size != gh * gw:
        raise SystemExit(f"dump holds {n} patches / {pos_idx.size} positions, not the {gh}x{gw} grid")
    table = t["v.position_embd.weight"]
    pos_engine = table[pos_idx.reshape(-1)].reshape(1, n, c).astype(np.float32)
    idx_engine = pos_idx.reshape(gh, gw)
    nps = int(round(table.shape[0] ** 0.5))                                                   # 70x70 bucket table, as vision_make_positions
    idx_tower = np.array([[int(np.floor(nps * y / gh)) * nps + int(np.floor(nps * x / gw)) for x in range(gw)] for y in range(gh)], dtype=np.int64)
    pos_tower = table[idx_tower.reshape(-1)].reshape(1, n, c).astype(np.float32)
    report = {"stage": "V01 rectangular tile: PyTorch FP32 tower (and ONNX) on the engine's dumped inputs", "frame": args.seq,
              "grid": [gh, gw], "inp_raw_ne": ne_px, "positions_ne": ne_pos, "embeddings_ne": ne_emb,
              "engine_vs_tower_position_indices": {"equal": bool(np.array_equal(idx_engine, idx_tower)),
                                                   "first_engine": idx_engine[:, :8].tolist(), "first_tower": idx_tower[:, :8].tolist()},
              "pixel_range": [float(px.min()), float(px.max())]}
    strip_t = torch.from_numpy(np.ascontiguousarray(strip))
    variants = {"engine_positions": pos_engine, "tower_positions": pos_tower}
    with torch.no_grad():
        for name, pos in variants.items():
            out = model(strip_t, torch.from_numpy(pos)).numpy()
            report[f"torch_{name}_vs_engine"] = agree(out, emb)
        if args.stages:
            # the tower's forward stage by stage against the engine's own intermediates
            stages = {}

            def cmp(name, mine, dim):
                p = args.stages / f"{name}.bin"
                if not p.is_file():
                    stages[name] = "not dumped"
                    return
                ref = np.fromfile(p, dtype=np.float32)
                if ref.size % dim:
                    stages[name] = f"dump holds {ref.size} elements, not rows of {dim}"
                    return
                ref = ref.reshape(-1, dim)
                a = mine.detach().numpy().reshape(-1, dim)
                stages[name] = agree(a, ref) if a.shape == ref.shape else f"shape {a.shape} vs {ref.shape}"

            x = strip_t.reshape(1, 3, patch, n, patch).permute(0, 3, 1, 2, 4).reshape(1, n, 3 * patch * patch)
            x = F.linear(x, model.pe_w, model.pe_b) + torch.from_numpy(pos_engine)
            cmp("pos_embed", x, c)
            for i in range(g["insert"] + 1):
                x = model.layers[i](x, n)
                cmp(f"layer_out_{i}", x, c)
            h = F.layer_norm(x, (c,), model.m_ln_w, model.m_ln_b, eps)
            cmp("vit_merger_attn_inp_normed", h, c)
            x = x + model.window_attn(h, gh, gw)
            cmp("vit_merger_attn_residual", x, c)
            x = model.downsample(x, gh, gw, model.m_ds_ln_w, model.m_ds_ln_b, model.m_up_w, model.m_up_b, model.m_dn_w, model.m_dn_b,
                                 lambda tt: F.gelu(tt, approximate="tanh"), True)
            cmp("vit_merger_ds_out", x, c)
            for i in range(g["insert"] + 1, g["layers"]):
                x = model.layers[i](x, n // 4)
                cmp(f"layer_out_{i}", x, c)
            x = F.layer_norm(x, (c,), model.post_ln_w, model.post_ln_b, eps)
            cmp("post_ln", x, c)
            x = model.downsample(x, gh // 2, gw // 2, model.mm_ln_w, model.mm_ln_b, model.mm_up_w, model.mm_up_b, model.mm_dn_w, model.mm_dn_b,
                                 lambda tt: F.gelu(tt), False)
            cmp("merger_out", x, x.shape[-1])
            report["stages_torch_vs_engine"] = stages
        if args.onnx:
            import onnxruntime as ort
            sess = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
            half = sess.get_inputs()[0].type == "tensor(float16)"
            for name, pos in variants.items():
                feed = {"pixels": strip, "pos": pos}
                if half:
                    feed = {k: v.astype(np.float16) for k, v in feed.items()}
                out = sess.run(["embeddings"], feed)[0].astype(np.float32)
                report[f"onnx_{name}_vs_engine"] = agree(out, emb)
                report[f"onnx_{name}_vs_torch_{name}"] = agree(out, model(strip_t, torch.from_numpy(pos)).numpy())
    text = json.dumps(report, ensure_ascii=False, indent=1)
    print(text)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "v01_rect_report.json").write_text(text + "\n", encoding="utf-8")
    sys.exit(0 if report["torch_engine_positions_vs_engine"]["cosine_min"] > 0.99 else 1)


if __name__ == "__main__":
    main()
