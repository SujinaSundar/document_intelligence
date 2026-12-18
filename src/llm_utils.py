"""Shared Gemini REST JSON helper with safe header auth, thought-part filtering, and fence stripping."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx


def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def post_gemini_generate_json(
    *,
    api_key: str,
    model: str,
    parts: list[dict[str, Any]],
    max_output_tokens: int = 4096,
    timeout: float = 60.0,
    http_client: httpx.Client | None = None,
) -> tuple[dict[str, Any], int, int, str]:
    """Call Gemini generateContent REST API and return (parsed_json, in_tokens, out_tokens, finish_reason)."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    headers = {"x-goog-api-key": api_key.strip()}
    body = {
        "contents": [{"parts": parts}],
        "generationConfig": {
            "temperature": 0.0,
            "maxOutputTokens": max_output_tokens,
            "responseMimeType": "application/json",
        },
    }

    client = http_client or httpx.Client(timeout=timeout)
    close_client = http_client is None
    try:
        resp = client.post(url, headers=headers, json=body)
        if resp.status_code >= 400:
            raise httpx.HTTPStatusError(
                f"Gemini HTTP {resp.status_code} ({model}): {resp.text[:300]}",
                request=resp.request,
                response=resp,
            )
        data = resp.json()
    finally:
        if close_client:
            client.close()

    candidates = data.get("candidates") or []
    if not candidates:
        raise ValueError(f"Gemini returned no candidates ({model}): {data}")

    cand = candidates[0]
    finish_reason = str(cand.get("finishReason") or "STOP")
    resp_parts = (cand.get("content") or {}).get("parts") or []
    text_chunks = [
        str(p.get("text", ""))
        for p in resp_parts
        if isinstance(p, dict) and not p.get("thought")
    ]
    cleaned = _strip_json_fences("".join(text_chunks))
    usage = data.get("usageMetadata") or {}
    in_tok = int(usage.get("promptTokenCount", 0))
    out_tok = int(usage.get("candidatesTokenCount", 0))

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        if finish_reason.lower() in {"length", "max_tokens"}:
            return {}, in_tok, out_tok, finish_reason
        if not cleaned.strip() and finish_reason.upper() != "STOP":
            # e.g. RECITATION: Gemini withheld the output; report that instead of an opaque JSON error
            raise ValueError(f"Gemini returned no content ({model}): finishReason={finish_reason}") from None
        raise

    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object from Gemini ({model}), got {type(parsed).__name__}")
    return parsed, in_tok, out_tok, finish_reason
