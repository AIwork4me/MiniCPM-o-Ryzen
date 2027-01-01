"""V04 / V05 / V03-alt - quantise the vision tower ONNX with AMD Quark for the XDNA 2 NPU.

    <vcvars64> <venv-vpm>/python perf/m02/npu/vpm_v04_quark.py --model <fp32 onnx> --calib <calib.npz> --out <dir> --config XINT8|A16W8|BF16

XINT8 = INT8 activations and weights, power-of-two scales, QDQ (the format the VitisAI EP's pattern
config is built around); A16W8 = BF16 activations with INT8 weights (mixed); BF16 = plain bfloat16.
Calibration runs the FP32 model on real frames (vpm_calib.py). The quantised model is then measured
and checked by vpm_v05_eval.py (NPU placement, latency, agreement with the FP32 references).
Run from a vcvars64 shell: Quark compiles its custom-op library once with cl.exe.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


class Reader:
    """One feed per calibration frame; Quark/ORT CalibrationDataReader protocol. The npz keys name
    the model's inputs: pixels+pos for the tower or its first half, hidden for the second half."""
    def __init__(self, arrays):
        self.arrays, self.keys, self.i = arrays, list(arrays), 0

    def get_next(self):
        if self.i >= len(self.arrays[self.keys[0]]):
            return None
        feed = {k: self.arrays[k][self.i:self.i + 1] for k in self.keys}
        self.i += 1
        return feed

    def rewind(self):
        self.i = 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--calib", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config", default="XINT8", choices=("XINT8", "A16W8", "A8W8", "BF16", "BFP16"))
    ap.add_argument("--frames", type=int, default=24, help="calibration frames to use")
    ap.add_argument("--label", default="", help="suffix for the output file name (e.g. the half A/B of a split tower)")
    args = ap.parse_args()
    import copy
    import quark.onnx as qo
    from quark.onnx import ModelQuantizer
    data = np.load(args.calib)
    reader = Reader({k: data[k][:args.frames] for k in data.files})
    # the new API: ModelQuantizer takes a QConfig (quark.onnx 0.11rc1); get_default_config returns the legacy class
    configs = {"XINT8": qo.XINT8_QCONFIG, "A16W8": qo.A16W8_QCONFIG, "A8W8": qo.A8W8_QCONFIG, "BF16": qo.BF16_QCONFIG, "BFP16": qo.BFP16_QCONFIG}
    config = copy.deepcopy(configs[args.config])
    config.use_external_data_format = True
    print("QConfig:", config.global_config, "extra:", config.extra_options)
    args.out.mkdir(parents=True, exist_ok=True)
    tag = "_" + args.label if args.label else ""
    out_model = args.out / f"vpm_o5_vit_{args.config.lower()}{tag}.onnx"
    quantizer = ModelQuantizer(config)
    t0 = time.perf_counter()
    quantizer.quantize_model(str(args.model), str(out_model), calibration_data_reader=reader)
    dt = time.perf_counter() - t0
    total = out_model.stat().st_size + sum(p.stat().st_size for p in args.out.glob(out_model.name + "*") if p != out_model)
    report = {"stage": f"Quark {args.config} quantisation", "config": args.config, "frames": args.frames, "seconds": round(dt, 1),
              "model": out_model.name, "total_mb": round(total / 1e6), "files": sorted(p.name for p in args.out.glob("*"))[:4]}
    (args.out / f"quant_{args.config.lower()}{tag}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
