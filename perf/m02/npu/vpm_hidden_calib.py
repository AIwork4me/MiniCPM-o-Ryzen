"""Calibration inputs for the second half of a split vision tower: run the FP32 first half in
ONNX Runtime (CPU) on the calibration frames and store its output as `hidden`.

    <venv-vpm>/python perf/m02/npu/vpm_hidden_calib.py --part-a <..._A.onnx> --calib <calib.npz> --out <hidden_calib.npz> [--frames 16]
"""
import argparse
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part-a", type=Path, required=True)
    ap.add_argument("--calib", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=16)
    args = ap.parse_args()
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    sess = ort.InferenceSession(str(args.part_a), so, providers=["CPUExecutionProvider"])
    data = np.load(args.calib)
    hidden = []
    for i in range(min(args.frames, len(data["pixels"]))):
        hidden.append(sess.run(None, {"pixels": data["pixels"][i:i + 1], "pos": data["pos"][i:i + 1]})[0])
    hidden = np.concatenate(hidden)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, hidden=hidden)
    print(f"hidden calibration: {hidden.shape} {hidden.dtype} -> {args.out}")


if __name__ == "__main__":
    main()
