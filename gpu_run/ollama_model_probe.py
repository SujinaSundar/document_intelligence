"""Probe Ollama vision models through the app's own VisionLLMExtractor on real Financial.pdf pages + a JSON text call.

usage: OLLAMA_BASE_URL=http://127.0.0.1:21434 python gpu_run/ollama_model_probe.py <model> [<model> ...]
"""
import email, json, sys, time
from email import policy
import httpx, pymupdf
sys.path.insert(0, ".")
from src.config import Settings  # noqa: E402
from src.extraction.extractors.vision_llm import VisionLLMExtractor  # noqa: E402

PAGES = [178, 205, 45]  # table page recovered by Gemini, the page Gemini could not parse, a needs_review page
msg = email.message_from_binary_file(open("demo_samples/Financial_Review_Incoming_Email.eml", "rb"), policy=policy.default)
pdf = next(p.get_content() for p in msg.iter_attachments() if (p.get_filename() or "").lower().endswith(".pdf"))
doc = pymupdf.open(stream=pdf, filetype="pdf")
pngs = {p: doc[p - 1].get_pixmap(dpi=300) for p in PAGES}

for model in sys.argv[1:]:
    s = Settings(local_only=True, ollama_vision_model=model, vision_max_retries=0)
    http = httpx.Client(timeout=300.0)
    t = time.perf_counter()
    r = http.post(f"{s.ollama_base_url}/api/chat", json={"model": model, "stream": False, "messages": [{"role": "user", "content": "hi"}], "options": {"num_predict": 1}})
    print(f"== {model}: load {time.perf_counter() - t:.1f}s HTTP {r.status_code} {r.text[:120] if r.status_code >= 400 else ''}", flush=True)
    if r.status_code >= 400:
        continue
    ext = VisionLLMExtractor(settings=s, http_client=http)
    for p, pix in pngs.items():
        t = time.perf_counter()
        try:
            res = ext.extract_page_png(pix.tobytes("png"), physical_page_num=p, img_width=pix.w, img_height=pix.h)
            text = " ".join(u.content_text for u in res.units)
            print(f"  page {p}: OK {time.perf_counter() - t:5.1f}s units={len(res.units)} tables={len(res.tables)} chars={len(text)} conf={res.mean_confidence:.2f} | {text[:110]!r}", flush=True)
        except Exception as e:
            print(f"  page {p}: FAIL {time.perf_counter() - t:5.1f}s {type(e).__name__}: {str(e)[:160]}", flush=True)
    t = time.perf_counter()
    q = {"model": model, "stream": False, "options": {"temperature": 0},
         "format": {"type": "object", "properties": {"answer": {"type": "string"}, "value": {"type": "number"}}, "required": ["answer", "value"]},
         "messages": [{"role": "user", "content": "Context: [C1] Departmental Group total net expenditure was GBP 36,533 million in 2024-25 and GBP 38,445 million in 2023-24. Question: what is the 2024-25 figure in GBP million? Cite [C1]."}]}
    r = http.post(f"{s.ollama_base_url}/api/chat", json=q)
    c = r.json().get("message", {}).get("content", "") if r.status_code == 200 else r.text[:150]
    print(f"  text-json: HTTP {r.status_code} {time.perf_counter() - t:4.1f}s {c[:150]!r}", flush=True)
