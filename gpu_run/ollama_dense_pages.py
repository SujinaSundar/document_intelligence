"""Dense-page check: run the app's VisionLLMExtractor (Ollama, current num_ctx/num_predict/split/fallback settings)
on pages that were cut off before, and compare the numbers it returns with the PDF text layer.

usage: OLLAMA_BASE_URL=http://127.0.0.1:21435 python gpu_run/ollama_dense_pages.py <out.json> [page ...]
"""
import email, json, re, sys, time
from email import policy
import httpx, pymupdf
sys.path.insert(0, ".")
from src.config import Settings  # noqa: E402
from src.extraction.extractors.vision_llm import VisionLLMExtractor  # noqa: E402

NUM = re.compile(r"\(?-?\d[\d,]*\.?\d*\)?")


def nums(text: str) -> set[str]:
    # numbers with >= 3 digits, normalised (no commas/brackets) so "(1,234)" == "1234"
    out = set()
    for m in NUM.findall(text):
        n = re.sub(r"[(),]", "", m).rstrip(".")
        if sum(c.isdigit() for c in n) >= 3:
            out.add(n)
    return out


assert nums("(1,234)") == {"1234"}

out_path = sys.argv[1]
pages = [int(p) for p in sys.argv[2:]] or [4, 7, 17, 178]
msg = email.message_from_binary_file(open("demo_samples/Financial_Review_Incoming_Email.eml", "rb"), policy=policy.default)
pdf = next(p.get_content() for p in msg.iter_attachments() if (p.get_filename() or "").lower().endswith(".pdf"))
doc = pymupdf.open(stream=pdf, filetype="pdf")

s = Settings(local_only=True)
print(f"model={s.ollama_vision_model} fallbacks={s.ollama_vision_fallback_models!r} num_ctx={s.ollama_num_ctx} num_predict={s.ollama_num_predict}", flush=True)
ext = VisionLLMExtractor(settings=s, http_client=httpx.Client(timeout=600.0))
report = []
for p in pages:
    page = doc[p - 1]
    ref = nums(page.get_text())
    pix = page.get_pixmap(dpi=300)
    t = time.perf_counter()
    row = {"page": p, "ref_numbers": len(ref)}
    try:
        res = ext.extract_page_png(pix.tobytes("png"), physical_page_num=p, img_width=pix.w, img_height=pix.h)
        text = " ".join(u.content_text for u in res.units)
        for tb in res.tables:
            text += " " + json.dumps(tb.model_dump() if hasattr(tb, "model_dump") else str(tb), default=str)
        got = nums(text)
        row.update(ok=True, secs=round(time.perf_counter() - t, 1), extractor=res.extractor,
                   units=len(res.units), tables=len(res.tables), chars=len(text), conf=res.mean_confidence,
                   split_rows=(res.raw_metadata or {}).get("split_rows") if hasattr(res, "raw_metadata") else None,
                   model_numbers=len(got), recall=round(len(ref & got) / len(ref), 3) if ref else None,
                   precision=round(len(ref & got) / len(got), 3) if (ref and got) else None,
                   missing=sorted(ref - got)[:25], extra=sorted(got - ref)[:25], text=text)
    except Exception as e:
        row.update(ok=False, secs=round(time.perf_counter() - t, 1), error=f"{type(e).__name__}: {e}"[:600])
    report.append(row)
    show = {k: v for k, v in row.items() if k not in ("text", "missing", "extra")}
    print(json.dumps(show), flush=True)
    if row.get("ok"):
        print(f"   missing(sample)={row['missing'][:10]} extra(sample)={row['extra'][:10]}", flush=True)
json.dump(report, open(out_path, "w"), indent=1)
