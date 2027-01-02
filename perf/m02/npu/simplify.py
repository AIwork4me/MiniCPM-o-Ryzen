"""onnxsim pass for the exported vision tower: fold constants, canonicalize, keep shapes fixed.

    python simplify.py <in.onnx> <out.onnx>
"""
import os
import sys

import onnx
import onnxsim

src, dst = sys.argv[1], sys.argv[2]
model, ok = onnxsim.simplify(src, overwrite_input_shapes={"pixels": [1, 3, 14, 14336], "pos": [1, 1024, 1152]})
print("simplified ok:", ok, "nodes", len(model.graph.node), "initializers", len(model.graph.initializer),
      "op types", sorted({n.op_type for n in model.graph.node}))
if model.ByteSize() < 1_900_000_000:
    onnx.save(model, dst)
else:
    onnx.save_model(model, dst, save_as_external_data=True, all_tensors_to_one_file=True,
                    location=os.path.basename(dst) + ".weights", size_threshold=0)
print("saved", dst, os.path.getsize(dst))
