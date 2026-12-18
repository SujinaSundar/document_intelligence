"""How compressible is the GPU det probability map, raw vs with near-zero values floored to 0?"""

import email
import os
import sys
import zlib
from email import policy

import cv2
import numpy as np
import pymupdf
from rapidocr_onnxruntime import RapidOCR

sys.path.insert(0, ".")
from src.gpu_remote import get_worker  # noqa: E402

msg = email.message_from_binary_file(open("demo_samples/Financial_Review_Incoming_Email.eml", "rb"), policy=policy.default)
pdf = next(p.get_content() for p in msg.iter_attachments() if (p.get_filename() or "").lower().endswith(".pdf"))
pix = pymupdf.open(stream=pdf, filetype="pdf")[119].get_pixmap(dpi=300)
img = cv2.cvtColor(np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[:, :, :3], cv2.COLOR_RGB2BGR)

ocr = RapidOCR()
cap = {}
orig = ocr.text_det.infer


def tap(x):
    cap["x"] = x
    out = orig(x)
    cap["cpu"] = out[0]
    return out


ocr.text_det.infer = tap
ocr.text_det(img)
gpu = get_worker(os.environ["GPU_INFER_CMD"]).infer("det", cap["x"])
for name, y in (("cpu-ort", cap["cpu"]), ("gpu", gpu)):
    for floor in (0.0, 1e-6, 1e-5, 1e-4):
        z = np.where(y < floor, 0, y).astype(np.float32) if floor else y
        print(f"{name:8s} floor={floor:<6g} zlib={len(zlib.compress(z.tobytes(), 1)) / 1e6:6.2f} MB  "
              f"mask_flips_vs_cpu={int(((z > 0.3) != (cap['cpu'] > 0.3)).sum())}  "
              f"frac_zero={float((z == 0).mean()):.3f}")
