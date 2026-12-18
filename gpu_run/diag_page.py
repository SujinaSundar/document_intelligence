"""Diagnose CPU-vs-GPU OCR differences on one page: compare each model's raw output on identical inputs."""

import email
import os
import sys
from email import policy

import cv2
import numpy as np
import pymupdf
from rapidocr_onnxruntime import RapidOCR

sys.path.insert(0, ".")
from src.gpu_remote import get_worker  # noqa: E402

pno = int(sys.argv[1])
msg = email.message_from_binary_file(open("demo_samples/Financial_Review_Incoming_Email.eml", "rb"), policy=policy.default)
pdf = next(p.get_content() for p in msg.iter_attachments() if (p.get_filename() or "").lower().endswith(".pdf"))
pix = pymupdf.open(stream=pdf, filetype="pdf")[pno - 1].get_pixmap(dpi=300)
img = cv2.cvtColor(np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[:, :, :3], cv2.COLOR_RGB2BGR)

ocr = RapidOCR()
worker = get_worker(os.environ["GPU_INFER_CMD"])
captured = {}
orig_det, orig_cls, orig_rec = ocr.text_det.infer, ocr.text_cls.infer, ocr.text_rec.session


def tap(name, sess):
    def call(x):
        out = sess(x)
        captured.setdefault(name, []).append((x, out[0]))
        return out
    return call


ocr.text_det.infer, ocr.text_cls.infer, ocr.text_rec.session = tap("det", orig_det), tap("cls", orig_cls), tap("rec", orig_rec)
ocr(img)
for name, calls in captured.items():
    worst = 0.0
    argmax_diff = 0
    for x, ref in calls:
        got = worker.infer(name, x)
        if name == "rec":
            argmax_diff += int((got.argmax(2) != ref.argmax(2)).sum())
            worst = max(worst, float(np.abs(got.max(2) - ref.max(2)).max()))
        elif name == "cls":
            argmax_diff += int((got.argmax(1) != ref.argmax(1)).sum())
            worst = max(worst, float(np.abs(got - ref).max()))
        else:
            worst = max(worst, float(np.abs(got - ref).max()))
            print(f"det input {x.shape}; pixels crossing 0.3 threshold differently: {int(((got > 0.3) != (ref > 0.3)).sum())}")
    print(f"{name}: calls={len(calls)} max_abs_diff={worst:.3e} argmax_mismatches={argmax_diff}")
