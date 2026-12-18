"""Run the docling_table extractor + completeness check on pages; print table_text_loss and whether the page
would escalate. usage: python gpu_run/text_loss_flag_check.py <pdf> <page> [<page> ...]"""
import sys

import pymupdf

sys.path.insert(0, ".")
from src.config import get_settings  # noqa: E402
from src.extraction.completeness import evaluate_page_completeness  # noqa: E402
from src.extraction.extractors import docling_ext as D  # noqa: E402

cfg = get_settings()
ext = D.DoclingLocalExtractor(cfg)
doc = pymupdf.open(sys.argv[1])
flagged = []
for pno in map(int, sys.argv[2:]):
    png = doc[pno - 1].get_pixmap(dpi=300).tobytes("png")
    res = ext.extract_page_png(png, physical_page_num=pno, mode=D.MODE_TABLE)
    rep = evaluate_page_completeness(res, png, cfg)
    loss = res.raw_metadata.get("table_text_loss")
    if loss:
        flagged.append(pno)
    print(f"p{pno}: tables={len(res.tables)} text_loss={loss} escalate={rep.needs_escalation} anomalies={rep.table_anomalies}", flush=True)
print("flagged:", flagged)
