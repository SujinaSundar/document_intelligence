"""OCR parity + speed check on real pages: local CPU RapidOCR vs the same RapidOCR with models on the GPU server.

Usage: python gpu_run/ocr_parity_check.py <eml> <out_json> [pages...]   (worker command from GPU_INFER_CMD)
"""

import email
import json
import os
import sys
import time
from email import policy

import cv2
import numpy as np
import pymupdf
from rapidocr_onnxruntime import RapidOCR

sys.path.insert(0, ".")
from src.gpu_remote import get_worker, make_remote_rapidocr  # noqa: E402

eml, out = sys.argv[1], sys.argv[2]
cmd = os.environ["GPU_INFER_CMD"]
pages = [int(p) for p in sys.argv[3:]] or [1, 2, 50, 120, 200]

msg = email.message_from_binary_file(open(eml, "rb"), policy=policy.default)
pdf = next(p.get_content() for p in msg.iter_attachments() if (p.get_filename() or "").lower().endswith(".pdf"))
doc = pymupdf.open(stream=pdf, filetype="pdf")

cpu, gpu = RapidOCR(), make_remote_rapidocr(cmd)
print("worker ready:", get_worker(cmd).ready)

rows = []
for pno in pages:
    pix = doc[pno - 1].get_pixmap(dpi=300)
    img = cv2.cvtColor(np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[:, :, :3], cv2.COLOR_RGB2BGR)
    t = time.perf_counter(); rc, _ = cpu(img); t_cpu = time.perf_counter() - t
    t = time.perf_counter(); rg, _ = gpu(img); t_gpu = time.perf_counter() - t
    tc = [r[1] for r in rc or []]
    tg = [r[1] for r in rg or []]
    same_lines = sum(a == b for a, b in zip(tc, tg))
    max_box = max((float(np.max(np.abs(np.array(a[0]) - np.array(b[0])))) for a, b in zip(rc or [], rg or [])), default=0.0)
    row = {
        "page": pno, "cpu_s": round(t_cpu, 2), "gpu_s": round(t_gpu, 2), "speedup": round(t_cpu / t_gpu, 2),
        "lines_cpu": len(tc), "lines_gpu": len(tg), "identical_lines": same_lines,
        "text_identical": tc == tg, "max_box_diff_px": round(max_box, 3),
    }
    rows.append(row)
    print(row, flush=True)

health = get_worker(cmd).health()
summary = {
    "pages": len(rows),
    "all_text_identical": all(r["text_identical"] for r in rows),
    "cpu_total_s": round(sum(r["cpu_s"] for r in rows), 2),
    "gpu_total_s": round(sum(r["gpu_s"] for r in rows), 2),
    "server_stats": health["stats"],
}
summary["speedup"] = round(summary["cpu_total_s"] / summary["gpu_total_s"], 2)
print("SUMMARY", json.dumps(summary))
json.dump({"rows": rows, "summary": summary, "device": health["device"]}, open(out, "w"), indent=2)
