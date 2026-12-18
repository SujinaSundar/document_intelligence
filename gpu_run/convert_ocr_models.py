"""Convert RapidOCR's ONNX models to TorchScript for the GPU container (which can only run its preinstalled torch).

Run with gpu_run/convert_env (torch==2.8.0 to match the container). Checks parity against onnxruntime at
input shapes different from the tracing shape, so dynamic H/W/batch must survive tracing.
"""

import sys
from pathlib import Path

import numpy as np
import onnx
import onnx.numpy_helper
import onnxruntime as ort
import torch
from onnx2torch import convert

# Tracing bakes these flags into every aten::_convolution call (runtime flags are then ignored). The default
# allow_tf32=True made the GPU run convs in TF32 (~1e-3 rel error) and moved OCR boxes; keep full fp32.
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False

SRC = Path(sys.argv[1])  # rapidocr_onnxruntime/models
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

MODELS = {
    # name: (file, trace shape, check shapes)
    "det": ("ch_PP-OCRv4_det_infer.onnx", (1, 3, 640, 480), [(1, 3, 736, 960), (1, 3, 1280, 928)]),
    # Tracing bakes the batch size into these models' reshapes, so they are traced at batch 1 and the
    # GPU server loops over the batch.
    "cls": ("ch_ppocr_mobile_v2.0_cls_infer.onnx", (1, 3, 48, 192), [(1, 3, 48, 192)]),
    "rec": ("ch_PP-OCRv4_rec_infer.onnx", (1, 3, 48, 320), [(1, 3, 48, 160), (1, 3, 48, 1024), (1, 3, 48, 2400)]),
}

def constants_to_initializers(m: onnx.ModelProto) -> onnx.ModelProto:
    """Paddle exports weights as Constant nodes; onnx2torch expects initializers. Same tensors, lossless."""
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


rng = np.random.default_rng(0)
ok = True
for name, (fname, trace_shape, check_shapes) in MODELS.items():
    path = SRC / fname
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    proto = constants_to_initializers(onnx.load(str(path)))
    if name == "rec":
        # ONNX shape inference stops at a Transpose in the rec head, so Conv outputs there have no rank and
        # onnx2torch can't map the following BatchNorm. A Conv with a 4-D weight always yields 4-D output:
        # declare rank 4 with symbolic sizes. Dynamic width is re-checked by the parity test below.
        # Reshape targets are computed at run time (Shape->Cast->Concat); tracing would freeze them at the
        # trace width. Measured with onnxruntime at widths 160/320/1024, exactly one dim varies per reshape,
        # so (batch fixed at 1) each becomes a constant with -1 in that slot -- exact, still width-dynamic.
        fixed_shapes = {
            "p2o.Reshape.64": [1, 120, -1],
            "p2o.Reshape.67": [1, -1, 3, 8, 15],
            "p2o.Reshape.68": [1, -1, 120],
            "p2o.Reshape.73": [1, -1, 3, 8, 15],
            "p2o.Reshape.74": [1, -1, 120],
            "p2o.Reshape.79": [1, 1, -1, 120],
        }
        for node in proto.graph.node:
            if node.op_type == "Reshape" and node.name in fixed_shapes:
                init_name = f"{node.name}.fixed_shape"
                proto.graph.initializer.append(
                    onnx.numpy_helper.from_array(np.array(fixed_shapes.pop(node.name), dtype=np.int64), init_name)
                )
                node.input[1] = init_name
        assert not fixed_shapes, f"reshape nodes not found: {list(fixed_shapes)}"
        proto = onnx.shape_inference.infer_shapes(proto)
        known = {v.name for v in proto.graph.value_info if v.type.tensor_type.HasField("shape")}
        for node in proto.graph.node:
            if node.op_type == "Conv" and node.output[0] not in known:
                proto.graph.value_info.append(
                    onnx.helper.make_tensor_value_info(node.output[0], onnx.TensorProto.FLOAT, ["n", "c", "h", "w"])
                )
    model = convert(proto).eval()  # in-memory: onnx2torch's path mode writes a temp file beside the model
    with torch.no_grad():
        traced = torch.jit.trace(model, torch.from_numpy(rng.standard_normal(trace_shape, dtype=np.float32)))
    traced = torch.jit.freeze(traced)
    for shape in check_shapes:
        x = rng.standard_normal(shape, dtype=np.float32) * 0.5
        ref = sess.run(None, {in_name: x})[0]
        with torch.no_grad():
            got = traced(torch.from_numpy(x))
        got = (got[0] if isinstance(got, (tuple, list)) else got).numpy()
        same_shape = got.shape == ref.shape
        err = float(np.max(np.abs(got - ref))) if same_shape else float("inf")
        print(f"{name} {shape}: shape {'OK' if same_shape else f'MISMATCH {got.shape} vs {ref.shape}'} max_abs_err={err:.2e}")
        ok &= same_shape and err < 1e-3
    traced.save(str(OUT / f"{name}.pt"))
    print(f"saved {name}.pt ({(OUT / f'{name}.pt').stat().st_size / 1e6:.1f} MB)")

print("PARITY", "OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
