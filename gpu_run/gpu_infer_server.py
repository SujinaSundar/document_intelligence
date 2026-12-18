"""GPU inference worker for the GPU container: RapidOCR det/cls/rec models as TorchScript on CUDA.

Constraints of the container: no network, every writable path mounted noexec (no new native code), and
SSH port forwarding disabled. So this uses only the preinstalled torch + numpy + stdlib and talks over the
stdin/stdout of the SSH command that starts it (client: src/gpu_remote.py). Models come from
gpu_run/convert_ocr_models.py (parity-checked against onnxruntime).

Protocol, both directions: one JSON header line, then `n` raw bytes.
  request  {"op": "infer", "model": "det"|"cls"|"rec", "arr": <codec meta>, "n": N} + encoded float32 input
           {"op": "health", "n": 0}
  response {"ok": true, "arr": <codec meta>, "n": N} + encoded output | {"ok": true, "health": {...}} | {"ok": false, "error": ...}

The link to the GPU host is slow (~7 MB/s), so arrays use a lossless codec (same code in src/gpu_remote.py):
  "pal"    - inputs are built from 8-bit pixels, so they hold few distinct floats: value table + zlib'd indices
  "raw"    - zlib'd float32 (det probability map)
  "argmax" - rec output: per-position argmax index + max prob only; RapidOCR's CTC decoder reads nothing else
"""

from __future__ import annotations

import json
import os
import sys
import time
import zlib

import numpy as np
import torch

MODEL_DIR = os.environ.get("OCR_MODEL_DIR", "/tmp/ocr_torch")
DEVICE = torch.device("cuda")
# TF32 (default for cuDNN convs on Ampere+) diverges from CPU fp32 enough to move detection boxes; keep full fp32.
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
# The profiling executor re-optimises per new input shape (every rec line width): measured 4.3x slower rec and
# 1.3 s det spikes. Plain execution: steady 18 ms det, no fused kernels.
torch._C._jit_set_profiling_executor(False)
torch._C._get_graph_executor_optimize(False)
# GPU sigmoid leaves ~1e-7 noise where onnxruntime-CPU gives exact 0 (6% vs 87% zeros), so the det map didn't
# compress (27.7 MB vs 0.9 MB per page). Flooring below this restores CPU's zeros; mask (>0.3) unchanged and
# box scores (means over box pixels) move by <1e-6.
DET_ZERO_FLOOR = 1e-6


def encode(arr: np.ndarray, argmax: bool = False) -> tuple[dict, bytes]:
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    meta = {"shape": list(arr.shape)}
    if argmax:  # (N, T, C) softmax -> index + prob per (N, T)
        idx, prob = arr.argmax(axis=-1).astype(np.int32), arr.max(axis=-1).astype(np.float32)
        return {**meta, "enc": "argmax"}, zlib.compress(idx.tobytes() + prob.tobytes(), 1)
    if arr.size > 4096:
        vals, inv = np.unique(arr, return_inverse=True)
        if len(vals) <= 65535:
            idx = inv.astype(np.uint8 if len(vals) <= 256 else np.uint16)
            return {**meta, "enc": "pal", "k": len(vals), "w": idx.itemsize}, vals.tobytes() + zlib.compress(idx.tobytes(), 1)
    return {**meta, "enc": "raw"}, zlib.compress(arr.tobytes(), 1)


def decode(meta: dict, body: bytes) -> np.ndarray:
    shape = tuple(meta["shape"])
    if meta["enc"] == "pal":
        vals = np.frombuffer(body[: 4 * meta["k"]], np.float32)
        idx = np.frombuffer(zlib.decompress(body[4 * meta["k"] :]), np.uint8 if meta["w"] == 1 else np.uint16)
        return vals[idx].reshape(shape)
    if meta["enc"] == "raw":
        return np.frombuffer(zlib.decompress(body), np.float32).reshape(shape).copy()
    raise ValueError(f"unknown encoding {meta['enc']}")

# cls/rec were traced at batch 1 (tracing bakes batch size into their reshapes): run batches as a loop.
PER_SAMPLE = {"det": False, "cls": True, "rec": True}
MODELS = {n: torch.jit.load(os.path.join(MODEL_DIR, f"{n}.pt"), map_location=DEVICE).eval() for n in PER_SAMPLE}
STATS = {n: {"calls": 0, "samples": 0, "gpu_seconds": 0.0} for n in MODELS}


def run(name: str, x: np.ndarray) -> np.ndarray:
    model = MODELS[name]
    with torch.inference_mode():
        t = time.perf_counter()
        xt = torch.from_numpy(x).to(DEVICE)
        if PER_SAMPLE[name]:
            outs = []
            for i in range(xt.shape[0]):
                o = model(xt[i : i + 1])
                outs.append(o[0] if isinstance(o, (tuple, list)) else o)
            y = torch.cat(outs, 0)
        else:
            y = model(xt)
            y = y[0] if isinstance(y, (tuple, list)) else y
        y = y.float().cpu().numpy()  # .cpu() synchronises, so the timing covers the GPU work
        s = STATS[name]
        s["gpu_seconds"] += time.perf_counter() - t
        s["calls"] += 1
        s["samples"] += int(x.shape[0])
    return y


def health() -> dict:
    return {
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu_mem_allocated_mb": round(torch.cuda.memory_allocated() / 2**20, 1),
        "stats": STATS,
    }


def main() -> None:
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr  # anything printed by accident must not corrupt the protocol stream

    def reply(header: dict, body: bytes = b"") -> None:
        header["n"] = len(body)
        out.write(json.dumps(header).encode() + b"\n" + body)
        out.flush()

    # Warm up (CUDA context + kernel selection) so the first real page isn't charged for it.
    for name, shape in {"det": (1, 3, 736, 736), "cls": (2, 3, 48, 192), "rec": (2, 3, 48, 320)}.items():
        run(name, np.zeros(shape, np.float32))
    for s in STATS.values():
        s.update(calls=0, samples=0, gpu_seconds=0.0)
    reply({"ok": True, "ready": health()})

    while True:
        line = inp.readline()
        if not line:  # client closed the SSH session: leave the per-run GPU stats in the client's stderr log
            print("GPU_WORKER_STATS " + json.dumps(health()), file=sys.stderr, flush=True)
            return
        req = json.loads(line)
        body = inp.read(int(req.get("n", 0)))
        try:
            if req["op"] == "health":
                reply({"ok": True, "health": health()})
            elif req["op"] == "infer" and req.get("model") in MODELS:
                t = time.perf_counter()
                y = run(req["model"], decode(req["arr"], body))
                if req["model"] == "det":
                    y[y < DET_ZERO_FLOOR] = 0.0
                meta, payload = encode(y, argmax=req["model"] == "rec")
                reply({"ok": True, "arr": meta, "server_s": round(time.perf_counter() - t, 4)}, payload)
            else:
                reply({"ok": False, "error": f"bad request: {req}"})
        except Exception as exc:  # noqa: BLE001 - report to the client, keep serving
            reply({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


if __name__ == "__main__":
    main()
