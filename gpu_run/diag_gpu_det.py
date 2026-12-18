"""Runs in the GPU container: container CPU vs GPU det output against onnxruntime-CPU references."""

import numpy as np
import torch

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
d = np.load("/tmp/diag_cases.npz")
for dev in ("cpu", "cuda"):
    m = torch.jit.load("/tmp/ocr_torch/det.pt", map_location=dev).eval()
    for case in ("rand736", "crop736", "full"):
        x, ref = d[f"{case}_x"], d[f"{case}_y"]
        with torch.inference_mode():
            y = m(torch.from_numpy(x).to(dev))
        y = (y[0] if isinstance(y, (tuple, list)) else y).float().cpu().numpy()
        err = np.abs(y - ref)
        r, c = np.unravel_index(err.argmax(), err.shape[2:])
        print(f"{dev:4s} {case:8s} max_abs={err.max():.3e} mean_abs={err.mean():.2e} flips={int(((y > 0.3) != (ref > 0.3)).sum())} worst_at=({r},{c}) of {err.shape[2:]}", flush=True)
