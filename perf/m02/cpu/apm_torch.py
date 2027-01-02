"""The MiniCPM-o 5.5 audio encoder (APM) in PyTorch, weights read from the audio GGUF, laid out exactly
like tools/omni/audition.cpp (build_whisper): mel -> conv1 (k3 s1 p1) -> GELU(erf) -> conv2 (k3 s2 p1)
-> GELU -> trim -> + positional (offset = cached chunks) -> 24 pre-LN encoder layers (Q with bias,
K without, V with; streaming KV cache up to 1500 positions; out proj) -> LN -> projector (linear1,
ReLU, linear2) -> average pool k5 s5 -> audio tokens (2048-d) for the LLM.

    python perf/m02/cpu/apm_torch.py --gguf <audio F16 gguf> --engine <engine src tree> --selftest
    python perf/m02/cpu/apm_torch.py ... --export <out.onnx> [--frames 104 --prefix 1 --suffix 1]

Geometry of one replay unit: 1 s of 16 kHz audio = 100 mel frames (hop 160), plus `redundancy` 2
frames on each side; conv2 halves the frame axis; trim_prefix/trim_suffix drop the redundant tokens
so every chunk contributes exactly 50 positions. Fixed per unit, so the exported graph has one shape
per cached length; n_cached is a dynamic axis (0, 50, ..., 1450).
"""
import argparse
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np


def load_reader(engine):
    spec = importlib.util.spec_from_file_location("o5_vit_export", Path(engine) / "tools/omni/convert/convert_o5_vit_coreml.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.read_gguf


def hparams_of(t):
    return {"n_mel": 80, "n_embd": t["encoder.conv1.bias"].shape[0], "n_layer": max(int(k.split(".")[2]) for k in t if k.startswith("encoder.blocks.")) + 1,
            "n_head": 16, "eps": 1e-5, "n_ctx": t["encoder.positional_embedding"].shape[0], "ffn": t["encoder.blocks.0.mlp.0.bias"].shape[0],
            "pool": 5, "out": t["audio_projector.linear2.bias"].shape[0]}


def build(torch, t):
    import torch.nn as nn
    import torch.nn.functional as F
    hp = hparams_of(t)
    g = lambda name: torch.from_numpy(np.ascontiguousarray(t[name])).float()

    class Layer(nn.Module):
        def __init__(self, i):
            super().__init__()
            p = f"encoder.blocks.{i}."
            self.ln0_w, self.ln0_b = g(p + "attn_ln.weight"), g(p + "attn_ln.bias")
            self.wq, self.bq = g(p + "attn.query.weight"), g(p + "attn.query.bias")
            self.wk = g(p + "attn.key.weight")                     # no bias, as in the engine
            self.wv, self.bv = g(p + "attn.value.weight"), g(p + "attn.value.bias")
            self.wo, self.bo = g(p + "attn.out.weight"), g(p + "attn.out.bias")
            self.ln1_w, self.ln1_b = g(p + "mlp_ln.weight"), g(p + "mlp_ln.bias")
            self.w1, self.b1 = g(p + "mlp.0.weight"), g(p + "mlp.0.bias")
            self.w2, self.b2 = g(p + "mlp.2.weight"), g(p + "mlp.2.bias")

        def forward(self, x, pk, pv, T):
            # x [1, T, C]; pk/pv [1, H, S, D] cached keys/values of this layer (S = n_cached).
            # T is a Python int: the chunk length is fixed, only the cache length is dynamic.
            h = F.layer_norm(x, (hp["n_embd"],), self.ln0_w, self.ln0_b, hp["eps"])
            H, D = hp["n_head"], hp["n_embd"] // hp["n_head"]
            q = F.linear(h, self.wq, self.bq).reshape(1, T, H, D).transpose(1, 2)
            k = F.linear(h, self.wk).reshape(1, T, H, D).transpose(1, 2)
            v = F.linear(h, self.wv, self.bv).reshape(1, T, H, D).transpose(1, 2)
            k = torch.cat([pk, k], dim=2)
            v = torch.cat([pv, v], dim=2)
            a = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(D)
            a = torch.matmul(torch.softmax(a, dim=-1), v)
            a = a.transpose(1, 2).reshape(1, T, hp["n_embd"])
            x = x + F.linear(a, self.wo, self.bo)
            h = F.layer_norm(x, (hp["n_embd"],), self.ln1_w, self.ln1_b, hp["eps"])
            h = F.linear(F.gelu(F.linear(h, self.w1, self.b1)), self.w2, self.b2)   # exact (erf) GELU = ggml_gelu
            return x + h, k, v

    class APM(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1_w, self.conv1_b = g("encoder.conv1.weight"), g("encoder.conv1.bias").reshape(-1)   # stored [C, 1]
            self.conv2_w, self.conv2_b = g("encoder.conv2.weight"), g("encoder.conv2.bias").reshape(-1)
            self.pos = g("encoder.positional_embedding")       # [n_ctx, C]
            self.layers = nn.ModuleList([Layer(i) for i in range(hp["n_layer"])])
            self.ln_w, self.ln_b = g("encoder.ln_post.weight"), g("encoder.ln_post.bias")
            self.p1_w, self.p1_b = g("audio_projector.linear1.weight"), g("audio_projector.linear1.bias")
            self.p2_w, self.p2_b = g("audio_projector.linear2.weight"), g("audio_projector.linear2.bias")
            self.hp = hp

        def forward(self, mel, past_k, past_v, pos, trim_prefix, trim_suffix):
            # mel [1, 80, F]; past_k/past_v [L, 1, H, S, D]; pos [1, T, C] = the positional rows of this
            # chunk (table[offset:offset+T]), gathered by the caller like the engine does; trim_* are Python ints
            F_frames = mel.shape[2]
            T_full = (F_frames - 1) // 2 + 1                 # conv output length: (F + 2 - 3)/2 + 1
            x = F.gelu(F.conv1d(mel, self.conv1_w, self.conv1_b, stride=1, padding=1))
            x = F.gelu(F.conv1d(x, self.conv2_w, self.conv2_b, stride=2, padding=1))   # [1, C, T']
            x = x.transpose(1, 2)                                                        # [1, T', C]
            T = T_full - trim_prefix - trim_suffix
            x = x[:, trim_prefix:T_full - trim_suffix]
            x = x + pos
            ks, vs = [], []
            for i, layer in enumerate(self.layers):
                x, k, v = layer(x, past_k[i], past_v[i], T)
                ks.append(k)
                vs.append(v)
            x = F.layer_norm(x, (hp["n_embd"],), self.ln_w, self.ln_b, hp["eps"])
            x = F.linear(F.relu(F.linear(x, self.p1_w, self.p1_b)), self.p2_w, self.p2_b)
            x = F.avg_pool1d(x.transpose(1, 2), hp["pool"], hp["pool"]).transpose(1, 2)   # [1, n_out, 2048]
            return x, torch.stack(ks), torch.stack(vs)

    return APM(), hp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--export", type=Path)
    ap.add_argument("--frames", type=int, default=104, help="mel frames of the window (100 + redundancy)")
    ap.add_argument("--prefix", type=int, default=1)
    ap.add_argument("--suffix", type=int, default=1)
    ap.add_argument("--cached", type=int, default=0, help="cached positions of the reference shape (the exported graph takes pos rows as an input, so any offset works)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--save-ref", type=Path, help="save mel/past inputs and the FP32 output for this cached length (.npz)")
    ap.add_argument("--time", action="store_true", help="time the torch forward (FP32, --threads)")
    args = ap.parse_args()
    import torch
    torch.set_num_threads(args.threads)
    t, meta = load_reader(args.engine)(args.gguf)
    model, hp = build(torch, t)
    T = (args.frames + 1) // 2 - args.prefix - args.suffix
    print(f"APM: {hp['n_layer']} layers, d={hp['n_embd']}, heads={hp['n_head']}, ffn={hp['ffn']}, ctx={hp['n_ctx']}; window {args.frames} mel frames -> {T} tokens -> {T // hp['pool']} audio tokens of {hp['out']}")
    H, D = hp["n_head"], hp["n_embd"] // hp["n_head"]
    torch.manual_seed(1234)
    mel = torch.randn(1, hp["n_mel"], args.frames) * 2 - 4          # log-mel range
    pk = torch.randn(hp["n_layer"], 1, H, args.cached, D) * 0.5 if args.cached else torch.zeros(hp["n_layer"], 1, H, 0, D)
    pv = torch.randn(hp["n_layer"], 1, H, args.cached, D) * 0.5 if args.cached else torch.zeros(hp["n_layer"], 1, H, 0, D)
    pos_rows = model.pos[args.cached:args.cached + T].unsqueeze(0)
    with torch.no_grad():
        out, k, v = model(mel, pk, pv, pos_rows, args.prefix, args.suffix)
        if args.time:
            import time
            ts = []
            for _ in range(6):
                t0 = time.perf_counter(); model(mel, pk, pv, pos_rows, args.prefix, args.suffix); ts.append((time.perf_counter() - t0) * 1000)
            print("torch FP32 ms:", [round(x, 1) for x in ts])
    print("forward ok:", tuple(out.shape), "cache", tuple(k.shape))
    if args.save_ref:
        args.save_ref.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.save_ref, mel=mel.numpy(), past_k=pk.numpy(), past_v=pv.numpy(), pos=pos_rows.numpy(), out=out.numpy(),
                 frames=args.frames, prefix=args.prefix, suffix=args.suffix, cached=args.cached)
    if args.export:
        args.export.parent.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            import torch.nn as nn

            class Fixed(nn.Module):
                """the three fixed ints become module attributes so the traced graph has exactly three inputs"""
                def __init__(self, apm, prefix, suffix, offset):
                    super().__init__()
                    self.apm, self.prefix, self.suffix, self.offset = apm, prefix, suffix, offset

                def forward(self, mel, past_k, past_v, pos):
                    return self.apm(mel, past_k, past_v, pos, self.prefix, self.suffix)

            torch.onnx.export(Fixed(model, args.prefix, args.suffix, args.cached), (mel, pk, pv, pos_rows), str(args.export), input_names=["mel", "past_k", "past_v", "pos"], output_names=["audio_tokens", "present_k", "present_v"],
                              opset_version=17, do_constant_folding=True, dynamo=False,
                              dynamic_axes={"past_k": {3: "cached"}, "past_v": {3: "cached"}, "present_k": {3: "total"}, "present_v": {3: "total"}})
        print("exported", args.export, args.export.stat().st_size // 1024, "KiB (+ external weights)")
    if args.selftest:
        # streaming == non-streaming: two chunks with a cache must equal one window over both chunks
        torch.manual_seed(0)
        with torch.no_grad():
            full = torch.randn(1, hp["n_mel"], 2 * args.frames)
            # chunk 1 (prefix 0, suffix 1), chunk 2 (prefix 1, suffix 0), each 50 tokens
            o1, k1, v1 = model(full[:, :, :args.frames + 2], pk, pv, model.pos[:T].unsqueeze(0), 0, 1)
            pk2 = torch.zeros(hp["n_layer"], 1, H, T, D); pv2 = torch.zeros(hp["n_layer"], 1, H, T, D)
            o2, _, _ = model(full[:, :, args.frames:], k1, v1, model.pos[T:2 * T].unsqueeze(0), 1, 0)
            print("selftest chunk outputs", tuple(o1.shape), tuple(o2.shape))


if __name__ == "__main__":
    main()
