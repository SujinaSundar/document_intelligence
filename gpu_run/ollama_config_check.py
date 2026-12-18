"""Offline check of the Ollama settings the run script uses: model names vs the container's 11435 tag list, and the
model/num_ctx/num_predict each of the app's three Ollama calls actually sends (captured with a fake server).

usage: python gpu_run/ollama_config_check.py   (with the env vars run_full_pipeline.ps1 -Ai ollama sets)
"""
import io
import json
import sys

import httpx
from PIL import Image

sys.path.insert(0, ".")
from src.config import Settings  # noqa: E402
from src.extraction.extractors.vision_llm import VisionLLMExtractor  # noqa: E402
from src.qa.thread_resolver import ThreadResolver  # noqa: E402
from src.qa.verifier import QAPipeline  # noqa: E402

# GET http://127.0.0.1:11435/api/tags in the container, booking 3 (2026-12-16) — the endpoint that can load models
TAGS_11435 = {
    "qwen3-vl:4b-instruct": {"params": "4.0B", "families": ["qwen3vl", "clip"]},
    "hf.co/ggml-org/GLM-4.6V-Flash-GGUF:Q4_K_M": {"params": "9.4B", "families": ["glm4"]},
    "qwen3-vl:8b-instruct": {"params": "8.8B", "families": ["qwen3vl"]},
    "qwen3.8:latest": {"params": "27.3B", "families": ["qwen35"]},
    "PaddleOCR-VL-1.6-0.9B:latest": {"params": "467M", "families": ["paddleocr"]},
}

s = Settings()
models = [s.ollama_vision_model] + [m.strip() for m in s.ollama_vision_fallback_models.split(",") if m.strip()]
print(f"LOCAL_ONLY={s.local_only} OLLAMA_BASE_URL={s.ollama_base_url} num_ctx={s.ollama_num_ctx} num_predict={s.ollama_num_predict}")
ok = True
for i, m in enumerate(models):
    found = m in TAGS_11435
    ok &= found
    print(f"  {'primary ' if i == 0 else 'fallback'} {m:45s} {'in 11435 tags ' + str(TAGS_11435[m]) if found else 'NOT IN 11435 TAGS'}")

sent: list[dict] = []


def handler(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    sent.append(body)
    return httpx.Response(200, json={"message": {"content": json.dumps({"units": []})}, "done_reason": "stop"})


client = httpx.Client(transport=httpx.MockTransport(handler))
buf = io.BytesIO()
Image.new("RGB", (32, 32), "white").save(buf, format="PNG")
calls = {
    "vision (page extraction)": lambda: VisionLLMExtractor(settings=s, http_client=client).extract_page_png(
        buf.getvalue(), physical_page_num=1, img_width=32, img_height=32),
    "thread resolution": lambda: ThreadResolver(settings=s, http_client=client)._call_ollama("thread", model=s.ollama_vision_model),
    "answer synthesis/check": lambda: QAPipeline(settings=s, http_client=client)._call_ollama("question", model=s.ollama_vision_model),
}
for name, fn in calls.items():
    n = len(sent)
    try:
        fn()
    except Exception as e:  # the fake reply needn't satisfy every schema; only the request matters
        print(f"    ({name}: fake reply rejected: {type(e).__name__})")
    b = sent[n]
    o = b["options"]
    good = b["model"] == s.ollama_vision_model and o.get("num_ctx") == s.ollama_num_ctx and o.get("num_predict") == s.ollama_num_predict
    ok &= good
    print(f"  {name:26s} model={b['model']} num_ctx={o.get('num_ctx')} num_predict={o.get('num_predict')} "
          f"temperature={o.get('temperature')} images={'yes' if b['messages'][0].get('images') else 'no'} -> {'OK' if good else 'MISMATCH'}")
print("ALL OK" if ok else "PROBLEMS FOUND")
