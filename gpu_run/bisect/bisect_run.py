"""Runs in the GPU container: first det intermediate where CUDA output departs from CPU output."""

import numpy as np
import torch

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
names = [line.split("\t") for line in open("/tmp/bisect/names.txt").read().splitlines()]
x = torch.from_numpy(np.load("/tmp/diag_cases.npz")["crop736_x"])

with torch.inference_mode():
    cpu = torch.jit.load("/tmp/bisect/det_all.pt", map_location="cpu")(x)
    gpu = torch.jit.load("/tmp/bisect/det_all.pt", map_location="cuda")(x.cuda())

shown = 0
for i, ((op, nm), a, b) in enumerate(zip(names, cpu, gpu)):
    b = b.float().cpu()
    err = (a - b).abs().max().item()
    rel = err / (a.abs().max().item() + 1e-12)
    if i == 0 or rel > 1e-4:
        print(f"{i:3d} {op:20s} {nm:40s} shape={tuple(a.shape)} max_abs={err:.3e} rel={rel:.3e}", flush=True)
        shown += 1
        if shown >= 15:
            break
print("compared", len(names), "outputs")
