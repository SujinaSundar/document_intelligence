"""Build a det TorchScript that also returns every intermediate tensor, to find where CUDA diverges from CPU.

Run with gpu_run/convert_env. Output: gpu_run/bisect/det_all.pt + names.txt (op type per output).
"""

import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx2torch import convert


def constants_to_initializers(m: onnx.ModelProto) -> onnx.ModelProto:
    """Same as convert_ocr_models.py (that module runs the conversion on import)."""
    g = m.graph
    keep = []
    for node in g.node:
        attr = node.attribute[0] if node.op_type == "Constant" and len(node.attribute) == 1 else None
        if attr is not None and attr.name == "value":
            t = onnx.TensorProto()
            t.CopyFrom(attr.t)
            t.name = node.output[0]
            g.initializer.append(t)
        else:
            keep.append(node)
    del g.node[:]
    g.node.extend(keep)
    return m


src = Path(sys.argv[1]) / "ch_PP-OCRv4_det_infer.onnx"
out = Path(__file__).parent / "bisect"
out.mkdir(exist_ok=True)

proto = constants_to_initializers(onnx.load(str(src)))
proto = onnx.shape_inference.infer_shapes(proto)
float_vals = {v.name for v in proto.graph.value_info if v.type.tensor_type.elem_type == onnx.TensorProto.FLOAT}
existing = {o.name for o in proto.graph.output}
names = []
for node in proto.graph.node:
    o = node.output[0]
    if o in float_vals and o not in existing:
        proto.graph.output.append(onnx.helper.make_tensor_value_info(o, onnx.TensorProto.FLOAT, None))
        names.append(f"{node.op_type}\t{node.name or o}")
model = convert(proto).eval()
with torch.no_grad():
    traced = torch.jit.freeze(torch.jit.trace(model, torch.zeros(1, 3, 736, 960), strict=False))
traced.save(str(out / "det_all.pt"))
(out / "names.txt").write_text("final\tfinal\n" + "\n".join(names) + "\n")
print(f"{len(names)} intermediate outputs; saved {out / 'det_all.pt'}")
