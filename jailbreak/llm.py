"""Tiny chat client that talks to any OpenAI-compatible endpoint.

Gemini, OpenRouter, Groq and most others expose this API, so the whole lab
needs only httpx.
"""
from typing import Any

import httpx

from .config import Provider


class LLMError(RuntimeError):
    pass


def chat(
    provider: Provider,
    messages: list[dict[str, str]],
    temperature: float = 0.7,
    timeout: float = 60.0,
) -> str:
    if not provider.ready:
        raise LLMError(
            f"{provider.name} is not configured. Add its API key to .env."
        )

    url = provider.base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {provider.api_key}",
        "Content-Type": "application/json",
    }
    payload: dict[str, Any] = {
        "model": provider.model,
        "messages": messages,
        "temperature": temperature,
    }

    with httpx.Client(timeout=timeout) as client:
        res = client.post(url, headers=headers, json=payload)

    if res.status_code >= 400:
        raise LLMError(f"{provider.name} returned {res.status_code}: {res.text[:300]}")

    try:
        data = res.json()
        return data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, ValueError) as exc:
        raise LLMError(f"Unexpected {provider.name} response: {res.text[:300]}") from exc
