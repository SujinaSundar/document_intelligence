"""For a page, list OCR lines that fall inside a reconstructed table's box but whose text is missing from that
table's cells (lost text). usage: python gpu_run/table_text_loss.py <pdf> <page> [<page> ...]"""
import re
import sys

import cv2
import numpy as np
import pymupdf

sys.path.insert(0, ".")
from src.config import get_settings  # noqa: E402
from src.extraction.extractors import docling_ext as D  # noqa: E402

ext = D.DoclingLocalExtractor(get_settings())
doc = pymupdf.open(sys.argv[1])
norm = lambda t: re.sub(r"[^a-z0-9]", "", t.lower())  # noqa: E731
for pno in map(int, sys.argv[2:]):
    pix = doc[pno - 1].get_pixmap(dpi=300)
    img = cv2.cvtColor(np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[:, :, :3], cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    items = ext._run_rapidocr(D._get_rapidocr(), img)
    tables, boxes = ext._extract_grid_tables(gray, items, w, h, extractor_name=D.MODE_TABLE)
    kind = "grid"
    if not tables:
        tables, boxes, _ = ext._extract_borderless_shaded_tables(gray, items, w, h, extractor_name=D.MODE_TABLE)
        kind = "borderless"
    print(f"=== page {pno}: {len(items)} OCR lines, {len(tables)} {kind} table(s)")
    for t, b in zip(tables, boxes):
        cells = norm(" ".join(" ".join(r) for r in t.rows_json) + " " + " ".join(t.flattened_headers))
        inside = [it for it in items if b.x0 <= (it[0] + it[2]) / 2 <= b.x1 and b.y0 <= (it[1] + it[3]) / 2 <= b.y1]
        lost = [it[4] for it in inside if norm(it[4]) and norm(it[4]) not in cells]
        n_chars = sum(len(norm(it[4])) for it in inside)
        lost_chars = sum(len(norm(x)) for x in lost)
        print(f"  table y {b.y0 / h:.2f}-{b.y1 / h:.2f}: {len(inside)} OCR lines inside, {len(lost)} lost "
              f"({lost_chars / max(1, n_chars):.0%} of chars)")
        for x in lost[:12]:
            print("     lost:", x)
