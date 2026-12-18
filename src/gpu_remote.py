"""Remote GPU OCR used when GPU_INFER_CMD is set (worker: gpu_run/gpu_infer_server.py).

RapidOCR runs unchanged on this machine (pre/post-processing, decoding); only its three neural-network
forward passes (det/cls/rec) go to the GPU worker, which runs TorchScript conversions of the same ONNX
models (parity-checked by gpu_run/convert_ocr_models.py). The worker is started by GPU_INFER_CMD (an ssh
command) and spoken to over that command's stdin/stdout: the GPU host allows no port forwarding.
Arrays travel in a lossless codec mirrored in gpu_run/gpu_infer_server.py (see its docstring).
"""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
import threading
import time
import zlib
from typing import Any

import numpy as np
from rapidocr_onnxruntime import RapidOCR


def encode(arr: np.ndarray) -> tuple[dict[str, Any], bytes]:
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    meta: dict[str, Any] = {"shape": list(arr.shape)}
    if arr.size > 4096:
        vals, inv = np.unique(arr, return_inverse=True)
        if len(vals) <= 65535:  # pixel-derived inputs: few distinct values
            idx = inv.astype(np.uint8 if len(vals) <= 256 else np.uint16)
            return {**meta, "enc": "pal", "k": len(vals), "w": idx.itemsize}, vals.tobytes() + zlib.compress(idx.tobytes(), 1)
    return {**meta, "enc": "raw"}, zlib.compress(arr.tobytes(), 1)


def decode(meta: dict[str, Any], body: bytes) -> np.ndarray:
    shape = tuple(meta["shape"])
    if meta["enc"] == "raw":
        return np.frombuffer(zlib.decompress(body), np.float32).reshape(shape).copy()
    if meta["enc"] == "pal":
        vals = np.frombuffer(body[: 4 * meta["k"]], np.float32)
        idx = np.frombuffer(zlib.decompress(body[4 * meta["k"] :]), np.uint8 if meta["w"] == 1 else np.uint16)
        return vals[idx].reshape(shape)
    if meta["enc"] == "argmax":
        # rec softmax sent as argmax + max only; rebuild an array with the same argmax/max (all CTC decode reads)
        raw = zlib.decompress(body)
        n = int(np.prod(shape[:-1]))
        idx = np.frombuffer(raw[: 4 * n], np.int32)
        prob = np.frombuffer(raw[4 * n :], np.float32)
        out = np.zeros((n, shape[-1]), np.float32)
        out[np.arange(n), idx] = prob
        return out.reshape(shape)
    raise ValueError(f"unknown encoding {meta['enc']}")


class GpuWorker:
    """One long-lived worker process per Python process; requests are serialised by a lock."""

    def __init__(self, command: str) -> None:
        self._proc = subprocess.Popen(shlex.split(command), stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self._lock = threading.Lock()
        self.ready = self._read()["ready"]  # blocks until models are loaded and warmed up on the GPU
        # per-model: calls, bytes out/in, wall seconds (round trip), server seconds (decode+GPU+encode)
        self.stats = {m: {"calls": 0, "sent": 0, "recv": 0, "wall_s": 0.0, "server_s": 0.0} for m in ("det", "cls", "rec")}
        self._t0 = time.perf_counter()

    def _read(self) -> dict[str, Any]:
        line = self._proc.stdout.readline()
        if not line:
            raise RuntimeError(f"GPU worker exited (code {self._proc.poll()}); check GPU_INFER_CMD and the ssh key")
        header = json.loads(line)
        header["body"] = self._proc.stdout.read(header.get("n", 0))
        if not header.get("ok"):
            raise RuntimeError(f"GPU worker error: {header.get('error')}")
        return header

    def _request(self, header: dict[str, Any], body: bytes = b"") -> dict[str, Any]:
        header["n"] = len(body)
        with self._lock:
            self._proc.stdin.write(json.dumps(header).encode() + b"\n" + body)
            self._proc.stdin.flush()
            return self._read()

    def infer(self, model: str, x: np.ndarray) -> np.ndarray:
        t = time.perf_counter()
        meta, body = encode(x)
        resp = self._request({"op": "infer", "model": model, "arr": meta}, body)
        out = decode(resp["arr"], resp["body"])
        s = self.stats[model]
        s["calls"] += 1
        s["sent"] += len(body)
        s["recv"] += len(resp["body"])
        s["wall_s"] += time.perf_counter() - t
        s["server_s"] += resp.get("server_s", 0.0)
        if sum(v["calls"] for v in self.stats.values()) % 50 == 0:
            self.log_stats()
        return out

    def log_stats(self) -> None:
        parts = [
            f"{m}:{s['calls']}c {s['sent'] / 1e6:.1f}/{s['recv'] / 1e6:.1f}MB wall={s['wall_s']:.1f}s srv={s['server_s']:.1f}s"
            for m, s in self.stats.items()
        ]
        print(f"GPU_CLIENT_STATS t={time.perf_counter() - self._t0:.0f}s " + " | ".join(parts), file=sys.stderr, flush=True)

    def health(self) -> dict[str, Any]:
        return self._request({"op": "health"})["health"]


_WORKERS: dict[str, GpuWorker] = {}
_WORKERS_LOCK = threading.Lock()


def get_worker(command: str) -> GpuWorker:
    with _WORKERS_LOCK:
        if command not in _WORKERS:
            _WORKERS[command] = GpuWorker(command)
        return _WORKERS[command]


class _RemoteSession:
    """Stands in for rapidocr's OrtInferSession: __call__(x) -> [output]; everything else delegates."""

    def __init__(self, local_session: Any, model: str, worker: GpuWorker) -> None:
        self._local = local_session
        self._model = model
        self._worker = worker

    def __call__(self, input_content: np.ndarray) -> list[np.ndarray]:
        return [self._worker.infer(self._model, input_content)]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._local, name)


def make_remote_rapidocr(command: str) -> RapidOCR:
    """A normal RapidOCR whose det/cls/rec model calls run on the remote GPU worker."""
    ocr = RapidOCR()
    worker = get_worker(command)
    ocr.text_det.infer = _RemoteSession(ocr.text_det.infer, "det", worker)
    ocr.text_cls.infer = _RemoteSession(ocr.text_cls.infer, "cls", worker)
    ocr.text_rec.session = _RemoteSession(ocr.text_rec.session, "rec", worker)
    return ocr
