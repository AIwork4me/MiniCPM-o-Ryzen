"""Turn the legacy exporter's Constant nodes (weights) into graph initializers so the VitisAI EP's
partitioner sees ordinary MatMul/Gemm weight inputs. Also renames ops the EP matches better.

    python perf/m02/npu/onnx_constants_to_initializers.py <in.onnx> <out.onnx>

External data is folded in (the output carries its weights inline when < 2 GB, else in one file).
"""
import sys
from pathlib import Path

import onnx
import numpy as np
from onnx import helper, numpy_helper, TensorProto


def convert(src, dst):
    model = onnx.load(str(src))  # loads external data next to the model
    graph = model.graph
    inits = {i.name for i in graph.initializer}
    keep, moved, skipped = [], 0, 0
    for node in graph.node:
        if node.op_type == "Constant" and len(node.output) == 1 and node.output[0] not in inits:
            for attr in node.attribute:
                if attr.name != "value":
                    continue
                t = attr.t
                if t.data_type == TensorProto.INT64 and not t.dims:
                    # scalar shape constants: keep them as Constant nodes, the EP/ORT handles those natively
                    keep.append(node)
                    skipped += 1
                else:
                    t.name = node.output[0]
                    graph.initializer.append(t)
                    inits.add(node.output[0])
                    moved += 1
                break
            continue
        keep.append(node)
    del graph.node[:]
    graph.node.extend(keep)
    onnx.checker.check_model(model)
    # weights inline when the protobuf stays under 2 GB, otherwise external
    total = sum(len(i.raw_data) for i in graph.initializer)
    if total > 1.9e9:
        onnx.save_model(model, str(dst), save_as_external_data=True, all_tensors_to_one_file=True, location=Path(dst).name + ".weights", size_threshold=0)
    else:
        onnx.save_model(model, str(dst))
    print(f"{Path(src).name}: {moved} Constant weights -> initializers, {skipped} scalar constants kept, {len(graph.node)} nodes, {len(graph.initializer)} initializers, {total/1e6:.0f} MB -> {dst}")


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2])
