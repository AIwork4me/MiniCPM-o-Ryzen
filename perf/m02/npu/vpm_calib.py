"""Calibration and test set for the vision tower (NPU quantisation V04/V05): real frames from the
replay packets and the Mac reference images, preprocessed the way the engine's thumbnail tile is
(640x480 JPEG -> bicubic 448x448 -> (x/255 - 0.5)/0.5 -> channel-major 14x14 patch strip), plus the
FP32 PyTorch output for the held-out test frames.

    <venv-vpm>/python perf/m02/npu/vpm_calib.py --engine <engine src> --gguf <vision gguf> --out <dir> [--test 6]

The strip layout is the one of tools/omni/convert/convert_o5_vit_coreml.py (synth_strip), which the
packed encoder's inp_raw follows too; the exact pixels of a real frame are checked against the
engine dump (V00) elsewhere - here they only need to be representative.
"""
import argparse
import base64
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np


def strip_of(img, patch=14, grid=32):
    x = img.astype(np.float32)
    x = (x / 255.0 - 0.5) / 0.5
    n = grid * grid
    strip = np.zeros((1, 3, patch, n * patch), dtype=np.float32)
    for py in range(grid):
        for px in range(grid):
            p = py * grid + px
            blk = x[py * patch:(py + 1) * patch, px * patch:(px + 1) * patch, :]      # [14, 14, 3]
            strip[0, :, :, p * patch:(p + 1) * patch] = blk.transpose(2, 0, 1)        # [c, pi, px] = synth_strip's layout
    return strip


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--packets", nargs="*", default=[".local/m02/packets/001-backpack-main.json", ".local/m02/packets/002-speed-main.json"])
    ap.add_argument("--extra-images", nargs="*", default=[], help="e.g. the Mac reference jpgs")
    ap.add_argument("--test", type=int, default=6)
    args = ap.parse_args()
    from PIL import Image
    import io
    import torch
    torch.set_num_threads(8)
    frames = []
    for p in args.packets:
        for u in json.loads(Path(p).read_text(encoding="utf-8")):
            for b64 in u.get("video_frames") or []:
                frames.append(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"))
    for p in args.extra_images:
        frames.append(Image.open(p).convert("RGB"))
    strips = np.concatenate([strip_of(np.asarray(im.resize((448, 448), Image.BICUBIC))) for im in frames])
    print(f"{len(frames)} frames -> strips {strips.shape}")
    spec = importlib.util.spec_from_file_location("o5_vit_export", Path(args.engine) / "tools/omni/convert/convert_o5_vit_coreml.py")
    conv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conv)
    t, meta = conv.read_gguf(args.gguf)
    conv.set_geometry(meta)
    g = conv.GEOM
    pos = conv.pos_rows(t["v.position_embd.weight"], g["grid"], g["grid"]).reshape(1, g["grid"] ** 2, g["dim"]).astype(np.float32)
    model = conv.ViT(t).eval()
    rng = np.random.default_rng(7)
    test_idx = sorted(rng.choice(len(strips), size=min(args.test, len(strips)), replace=False).tolist())
    calib_idx = [i for i in range(len(strips)) if i not in test_idx]
    outs = []
    with torch.no_grad():
        for i in test_idx:
            outs.append(model(torch.from_numpy(strips[i:i + 1]), torch.from_numpy(pos)).numpy())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "calib.npz", pixels=strips[calib_idx], pos=np.repeat(pos, len(calib_idx), axis=0))
    np.savez(out / "test.npz", pixels=strips[test_idx], pos=np.repeat(pos, len(test_idx), axis=0), out=np.concatenate(outs), index=np.array(test_idx))
    print("calibration", len(calib_idx), "test", len(test_idx), "->", out)


if __name__ == "__main__":
    main()
