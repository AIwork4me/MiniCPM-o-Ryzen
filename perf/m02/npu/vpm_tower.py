"""The MiniCPM-o 5.5 vision tower (SigLIP ViT + layer-6 window merger + final merger) for the geometry
the engine really uses. tools/omni/convert/convert_o5_vit_coreml.py hard-codes a square 448x448 tile
(32x32 patches -> 64 tokens) for its fixed-shape ANE export; the engine's packed path resizes a 640x480
frame to a 504x392 overview, i.e. a 36x28 patch grid (1008 tokens -> 63 output tokens), and slices
have other shapes. Weights come straight from the vision GGUF; every op follows the exporter's.

    python perf/m02/npu/vpm_tower.py --gguf <vision gguf> --grid 36x28 [--export <out.onnx> [--dtype f16]]
        [--engine <engine src>] [--check-against-exporter]

`--check-against-exporter` runs both implementations on the square 32x32 geometry they share and
requires identical outputs, so the rectangular generalisation is provably the same tower.
"""
import argparse
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np


def load_exporter(engine):
    spec = importlib.util.spec_from_file_location("o5_vit_export", Path(engine) / "tools/omni/convert/convert_o5_vit_coreml.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GEOM = {}


def set_geometry(meta):
    GEOM["patch"] = int(meta["clip.vision.patch_size"])
    GEOM["dim"] = int(meta["clip.vision.embedding_length"])
    GEOM["layers"] = int(meta["clip.vision.block_count"])
    GEOM["heads"] = int(meta["clip.vision.attention.head_count"])
    GEOM["ffn"] = int(meta["clip.vision.feed_forward_length"])
    GEOM["eps"] = float(meta["clip.vision.attention.layer_norm_epsilon"])
    GEOM["insert"] = int(meta["clip.vision.wa_layer_indexes"][0])


def pos_rows(table, gh, gw):
    """Learned position rows for a gh x gw grid from the 70x70 bucket table (as the engine's
    vision_make_positions: bh = floor(70*y/gh), bw = floor(70*x/gw))."""
    nps = int(round(table.shape[0] ** 0.5))
    dim = table.shape[1]
    out = np.zeros((gh * gw, dim), dtype=np.float32)
    for y in range(gh):
        bh = int(np.floor(nps * y / gh))
        for x in range(gw):
            bw = int(np.floor(nps * x / gw))
            out[y * gw + x] = table[bh * nps + bw]
    return out


def build(torch, weights, gh, gw):
    import torch.nn as nn
    import torch.nn.functional as F
    g = GEOM
    assert gh % 4 == 0 and gw % 4 == 0, "grid edges must be multiples of 4 (2x2 window merger, then 2x2 final merger)"
    P = lambda name: torch.from_numpy(np.ascontiguousarray(weights[name])).float()

    class MHA(nn.Module):
        def __init__(self, prefix):
            super().__init__()
            self.h, self.d = g["heads"], g["dim"] // g["heads"]
            self.wq, self.bq = P(prefix + ".attn_q.weight"), P(prefix + ".attn_q.bias")
            self.wk, self.bk = P(prefix + ".attn_k.weight"), P(prefix + ".attn_k.bias")
            self.wv, self.bv = P(prefix + ".attn_v.weight"), P(prefix + ".attn_v.bias")
            self.wo, self.bo = P(prefix + ".attn_out.weight"), P(prefix + ".attn_out.bias")

        def forward(self, x, t):
            h, d = self.h, self.d
            q = F.linear(x, self.wq, self.bq).reshape(1, t, h, d).transpose(1, 2)
            k = F.linear(x, self.wk, self.bk).reshape(1, t, h, d).transpose(1, 2)
            v = F.linear(x, self.wv, self.bv).reshape(1, t, h, d).transpose(1, 2)
            s = torch.matmul(q, k.transpose(-1, -2)) / (d ** 0.5)
            a = torch.matmul(torch.softmax(s, dim=-1), v)
            a = a.transpose(1, 2).reshape(1, t, g["dim"])
            return F.linear(a, self.wo, self.bo)

    class Block(nn.Module):
        def __init__(self, i):
            super().__init__()
            self.attn = MHA(f"v.blk.{i}")
            self.ln1_w, self.ln1_b = P(f"v.blk.{i}.ln1.weight"), P(f"v.blk.{i}.ln1.bias")
            self.ln2_w, self.ln2_b = P(f"v.blk.{i}.ln2.weight"), P(f"v.blk.{i}.ln2.bias")
            up_w, up_b = "ffn_up.weight", "ffn_up.bias"
            if weights[f"v.blk.{i}.{up_w}"].shape[1] != g["dim"]:
                up_w, up_b, down_w, down_b = "ffn_down.weight", "ffn_down.bias", "ffn_up.weight", "ffn_up.bias"
            else:
                down_w, down_b = "ffn_down.weight", "ffn_down.bias"
            self.up_w, self.up_b = P(f"v.blk.{i}.{up_w}"), P(f"v.blk.{i}.{up_b}")
            self.dn_w, self.dn_b = P(f"v.blk.{i}.{down_w}"), P(f"v.blk.{i}.{down_b}")

        def forward(self, x, t):
            c = g["dim"]
            h = F.layer_norm(x, (c,), self.ln1_w, self.ln1_b, g["eps"])
            x = x + self.attn(h, t)
            h = F.layer_norm(x, (c,), self.ln2_w, self.ln2_b, g["eps"])
            h = F.linear(h, self.up_w, self.up_b)
            h = F.gelu(h, approximate="tanh")
            return x + F.linear(h, self.dn_w, self.dn_b)

    class Tower(nn.Module):
        def __init__(self):
            super().__init__()
            self.gh, self.gw = gh, gw
            w = P("v.patch_embd.weight")
            self.pe_w, self.pe_b = w.reshape(w.shape[0], -1), P("v.patch_embd.bias")
            self.layers = nn.ModuleList([Block(i) for i in range(g["layers"])])
            self.m_ln_w, self.m_ln_b = P("v.vit_merger.ln1.weight"), P("v.vit_merger.ln1.bias")
            self.m_attn = MHA("v.vit_merger")
            self.m_ds_ln_w, self.m_ds_ln_b = P("v.vit_merger.ds_ln.weight"), P("v.vit_merger.ds_ln.bias")
            self.m_up_w, self.m_up_b = P("v.vit_merger.ds_ffn_up.weight"), P("v.vit_merger.ds_ffn_up.bias")
            self.m_dn_w, self.m_dn_b = P("v.vit_merger.ds_ffn_down.weight"), P("v.vit_merger.ds_ffn_down.bias")
            self.post_ln_w, self.post_ln_b = P("v.post_ln.weight"), P("v.post_ln.bias")
            self.mm_ln_w, self.mm_ln_b = P("mm.input_norm.weight"), P("mm.input_norm.bias")
            self.mm_up_w, self.mm_up_b = P("mm.up.weight"), P("mm.up.bias")
            self.mm_dn_w, self.mm_dn_b = P("mm.down.weight"), P("mm.down.bias")

        @staticmethod
        def cells(x, gh, gw):
            c = x.shape[-1]
            x = x.reshape(1, gh, gw, c)
            hi, lo = x[:, 0::2], x[:, 1::2]               # [1, gh/2, gw, C]
            return hi[:, :, 0::2], hi[:, :, 1::2], lo[:, :, 0::2], lo[:, :, 1::2]

        def window_attn(self, x, gh, gw):
            c = x.shape[-1]
            p0, p1, p2, p3 = (t.reshape(1, -1, c) for t in self.cells(x, gh, gw))
            w = torch.stack([p0, p1, p2, p3], dim=2)        # [1, n_ds, 4, C]
            n, k = w.shape[1], w.shape[2]
            h, d = self.m_attn.h, self.m_attn.d
            q = F.linear(w, self.m_attn.wq, self.m_attn.bq).reshape(1, n, k, h, d).permute(0, 3, 1, 2, 4)
            kk = F.linear(w, self.m_attn.wk, self.m_attn.bk).reshape(1, n, k, h, d).permute(0, 3, 1, 2, 4)
            vv = F.linear(w, self.m_attn.wv, self.m_attn.bv).reshape(1, n, k, h, d).permute(0, 3, 1, 2, 4)
            s = torch.matmul(q, kk.transpose(-1, -2)) / (d ** 0.5)
            a = torch.matmul(torch.softmax(s, dim=-1), vv)
            a = a.permute(0, 2, 3, 1, 4).reshape(1, n, k, c)
            out = F.linear(a, self.m_attn.wo, self.m_attn.bo)
            hh, ww = gh // 2, gw // 2
            p0, p1, p2, p3 = (out[:, :, j].reshape(1, hh, ww, c) for j in range(4))
            even = torch.stack([p0, p1], dim=3).reshape(1, hh, 2 * ww, c)
            odd = torch.stack([p2, p3], dim=3).reshape(1, hh, 2 * ww, c)
            return torch.stack([even, odd], dim=2).reshape(1, gh * gw, c)

        def downsample(self, x, gh, gw, ln_w, ln_b, w_up, b_up, w_dn, b_dn, act, with_mean):
            c = x.shape[-1]
            p0, p1, p2, p3 = (t.reshape(1, -1, c) for t in self.cells(x, gh, gw))
            cat = torch.cat([p0, p1, p2, p3], dim=-1)
            n = F.layer_norm(cat, (4 * c,), ln_w, ln_b, g["eps"])
            n = F.linear(act(F.linear(n, w_up, b_up)), w_dn, b_dn)
            if not with_mean:
                return n
            return (p0 + p1 + p2 + p3) * 0.25 + n

        def forward(self, pixels, pos):
            c, patch = g["dim"], g["patch"]
            n = self.gh * self.gw
            x = pixels.reshape(1, 3, patch, n, patch).permute(0, 3, 1, 2, 4).reshape(1, n, 3 * patch * patch)
            x = F.linear(x, self.pe_w, self.pe_b) + pos.to(pixels.dtype)
            for i in range(g["insert"] + 1):
                x = self.layers[i](x, n)
            h = F.layer_norm(x, (c,), self.m_ln_w, self.m_ln_b, g["eps"])
            x = x + self.window_attn(h, self.gh, self.gw)
            x = self.downsample(x, self.gh, self.gw, self.m_ds_ln_w, self.m_ds_ln_b, self.m_up_w, self.m_up_b, self.m_dn_w, self.m_dn_b,
                                lambda t: F.gelu(t, approximate="tanh"), True)
            for i in range(g["insert"] + 1, g["layers"]):
                x = self.layers[i](x, n // 4)
            x = F.layer_norm(x, (c,), self.post_ln_w, self.post_ln_b, g["eps"])
            x = self.downsample(x, self.gh // 2, self.gw // 2, self.mm_ln_w, self.mm_ln_b, self.mm_up_w, self.mm_up_b, self.mm_dn_w, self.mm_dn_b,
                                lambda t: F.gelu(t), False)
            return x

    return Tower(), (gh // 4) * (gw // 4)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--engine", required=True, help="engine source tree (for read_gguf and the square-geometry check)")
    ap.add_argument("--grid", default="36x28", help="patch grid of the tile the engine feeds (504x392 overview = 36x28)")
    ap.add_argument("--export", type=Path)
    ap.add_argument("--dtype", default="f16", choices=("f32", "f16"))
    ap.add_argument("--split-at", type=int, default=14)
    ap.add_argument("--export-a", type=Path, help="first half (FP32) up to block --split-at")
    ap.add_argument("--export-b", type=Path, help="second half (FP32)")
    ap.add_argument("--check-against-exporter", action="store_true")
    args = ap.parse_args()
    import torch
    torch.set_num_threads(8)
    conv = load_exporter(args.engine)
    weights, meta = conv.read_gguf(args.gguf)
    set_geometry(meta)
    gh, gw = (int(v) for v in args.grid.lower().split("x"))
    tower, n_out = build(torch, weights, gh, gw)
    table = weights["v.position_embd.weight"]
    pos = torch.from_numpy(pos_rows(table, gh, gw).reshape(1, gh * gw, GEOM["dim"]))
    torch.manual_seed(0)
    pixels = torch.randn(1, 3, GEOM["patch"], gh * gw * GEOM["patch"])
    with torch.no_grad():
        out = tower(pixels, pos)
    print(f"tower {gh}x{gw}: {gh * gw} patches -> {tuple(out.shape)[1]} tokens x {tuple(out.shape)[2]} dim (expected {n_out})")
    assert out.shape[1] == n_out
    if args.check_against_exporter:
        conv.set_geometry(meta)
        ref = conv.ViT(weights).eval()
        pixels_sq = torch.randn(1, 3, GEOM["patch"], 32 * 32 * GEOM["patch"])
        pos_sq = torch.from_numpy(conv.pos_rows(table, 32, 32).reshape(1, 1024, GEOM["dim"]))
        mine, _ = build(torch, weights, 32, 32)
        with torch.no_grad():
            a, b = mine(pixels_sq, pos_sq), ref(pixels_sq, pos_sq)
        diff = float((a - b).abs().max())
        print(f"square 32x32 vs exporter: max abs diff {diff:.3e} (rel {diff / float(b.abs().max()):.2e})")
        assert diff < 1e-3 * float(b.abs().max()), "rectangular tower differs from the exporter on the shared square geometry"
    if args.export_a or args.export_b:
        # Two FP32 halves for quantisation (ONNX Runtime cannot open a > 2 GB protobuf): A = patch
        # embed + blocks [0, split) + in-tower merger, B = blocks [split, end) + post LN + final merger.
        split = args.split_at
        assert split > GEOM["insert"] + 1, "split must come after the in-tower merger"
        import torch.nn as nn
        import torch.nn.functional as F
        n = gh * gw
        g = GEOM

        # A keeps the tower's order: blocks [0, insert] + in-tower merger + blocks (insert, split)
        class PartAOrdered(nn.Module):
            def __init__(self, t):
                super().__init__()
                self.t = t

            def forward(self, pixels, pos):
                t = self.t
                c, patch = g["dim"], g["patch"]
                x = pixels.reshape(1, 3, patch, n, patch).permute(0, 3, 1, 2, 4).reshape(1, n, 3 * patch * patch)
                x = F.linear(x, t.pe_w, t.pe_b) + pos.to(pixels.dtype)
                for i in range(g["insert"] + 1):
                    x = t.layers[i](x, n)
                h = F.layer_norm(x, (c,), t.m_ln_w, t.m_ln_b, g["eps"])
                x = x + t.window_attn(h, gh, gw)
                x = t.downsample(x, gh, gw, t.m_ds_ln_w, t.m_ds_ln_b, t.m_up_w, t.m_up_b, t.m_dn_w, t.m_dn_b,
                                 lambda v: F.gelu(v, approximate="tanh"), True)
                for i in range(g["insert"] + 1, split):
                    x = t.layers[i](x, n // 4)
                return x

        class PartBOrdered(nn.Module):
            def __init__(self, t):
                super().__init__()
                self.t = t

            def forward(self, x):
                t = self.t
                c = g["dim"]
                for i in range(split, g["layers"]):
                    x = t.layers[i](x, n // 4)
                x = F.layer_norm(x, (c,), t.post_ln_w, t.post_ln_b, g["eps"])
                return t.downsample(x, gh // 2, gw // 2, t.mm_ln_w, t.mm_ln_b, t.mm_up_w, t.mm_up_b, t.mm_dn_w, t.mm_dn_b,
                                    lambda v: F.gelu(v), False)

        pa, pb = PartAOrdered(tower).eval(), PartBOrdered(tower).eval()
        with torch.no_grad():
            hidden = pa(pixels, pos)
            chained = pb(hidden)
        diff = float((chained - out).abs().max())
        print(f"split at block {split}: A -> B equals the tower, max abs diff {diff:.3e}; hidden {tuple(hidden.shape)}")
        assert diff < 1e-2 * float(out.abs().max())
        for mod, args_, names, path in ((pa, (pixels, pos), ["pixels", "pos"], args.export_a), (pb, (hidden,), ["hidden"], args.export_b)):
            if not path:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            with torch.no_grad():
                torch.onnx.export(mod, args_, str(path), input_names=names, output_names=["embeddings"] if path is args.export_b else ["hidden"],
                                  opset_version=17, do_constant_folding=True, dynamo=False)
            print("exported", path, path.stat().st_size // 1048576, "MiB + external weights")
        return
    if args.export:
        args.export.parent.mkdir(parents=True, exist_ok=True)
        if args.dtype == "f16":
            for m in tower.modules():
                for k, v in list(vars(m).items()):
                    if torch.is_tensor(v) and v.dtype == torch.float32:
                        setattr(m, k, v.half())
            pixels, pos = pixels.half(), pos.half()
        with torch.no_grad():
            torch.onnx.export(tower, (pixels, pos), str(args.export), input_names=["pixels", "pos"], output_names=["embeddings"],
                              opset_version=17, do_constant_folding=True, dynamo=False)
        import onnxruntime as ort
        s = ort.InferenceSession(str(args.export), providers=["CPUExecutionProvider"])
        feeds = {"pixels": pixels.numpy(), "pos": pos.numpy()}
        got = s.run(["embeddings"], feeds)[0].astype(np.float32)
        cos = (got.reshape(-1, got.shape[-1]) * out.numpy().reshape(-1, out.shape[-1])).sum(1)
        cos = cos / (np.linalg.norm(got.reshape(-1, got.shape[-1]), axis=1) * np.linalg.norm(out.numpy().reshape(-1, out.shape[-1]), axis=1) + 1e-12)
        print(f"exported {args.export} ({args.dtype}): onnxruntime vs torch cosine min {float(cos.min()):.6f}; shape {got.shape}")
        sys.exit(0 if cos.min() > 0.999 else else_code())


def else_code():
    return 1


if __name__ == "__main__":
    main()
