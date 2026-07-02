"""
Minimal LLM client abstraction.

We deliberately don't hard-wire to one vendor: the assignment explicitly
lists Gemini / Groq / OpenRouter free tiers as fair game, and whoever runs
this in review may only have one of those keys. Two paths are supported:

  1. OpenAI-compatible chat completions (default). Works unmodified with
     Groq, OpenRouter, Together, local vLLM/Ollama-with-OpenAI-shim, or
     OpenAI itself — just change LLM_BASE_URL / LLM_API_KEY / LLM_MODEL.
  2. Anthropic's native Messages API, if ANTHROPIC_API_KEY is set and
     LLM_PROVIDER=anthropic.

Both paths expose the same `complete(messages, system, json_mode) -> str`
call so the rest of the app (agent.py) never has to know which vendor is
behind it.
"""
from __future__ import annotations

import json
import os
import time

import httpx

DEFAULT_TIMEOUT = 20.0
RATE_LIMIT_MAX_RETRIES = 2
RATE_LIMIT_BASE_DELAY_S = 1.5


class LLMError(RuntimeError):
    pass


class RateLimitError(LLMError):
    pass


class LLMClient:
    def __init__(self):
        self.provider = os.getenv("LLM_PROVIDER", "openai_compat")
        self.model = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
        self.api_key = os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY")
        self.base_url = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
        self.anthropic_key = os.getenv("ANTHROPIC_API_KEY")
        self.anthropic_model = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
        self.timeout = float(os.getenv("LLM_TIMEOUT", DEFAULT_TIMEOUT))

    @property
    def configured(self) -> bool:
        if self.provider == "anthropic":
            return bool(self.anthropic_key)
        return bool(self.api_key)

    def complete(self, messages: list[dict], system: str, json_mode: bool = False, max_tokens: int = 700) -> str:
        if self.provider == "anthropic":
            return self._complete_anthropic(messages, system, max_tokens)
        return self._complete_openai_compat(messages, system, json_mode, max_tokens)

    # ---- OpenAI-compatible (Groq / OpenRouter / OpenAI / local) ----
    def _complete_openai_compat(self, messages, system, json_mode, max_tokens) -> str:
        if not self.api_key:
            raise LLMError("No LLM_API_KEY / GROQ_API_KEY / OPENAI_API_KEY configured")
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}] + messages,
            "temperature": 0.2,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        url = f"{self.base_url.rstrip('/')}/chat/completions"

        last_error = None
        for attempt in range(RATE_LIMIT_MAX_RETRIES + 1):
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(url, json=payload, headers=headers)
            if resp.status_code == 429:
                retry_after = resp.headers.get("retry-after")
                delay = float(retry_after) if retry_after else RATE_LIMIT_BASE_DELAY_S * (attempt + 1)
                last_error = RateLimitError(f"Rate limited (429): {resp.text[:300]}")
                if attempt < RATE_LIMIT_MAX_RETRIES:
                    time.sleep(min(delay, 5.0))
                    continue
                raise last_error
            if resp.status_code >= 400:
                raise LLMError(f"LLM call failed ({resp.status_code}): {resp.text[:500]}")
            data = resp.json()
            return data["choices"][0]["message"]["content"]
        raise last_error  # pragma: no cover — unreachable, loop always returns or raises

    # ---- Anthropic native ----
    def _complete_anthropic(self, messages, system, max_tokens) -> str:
        if not self.anthropic_key:
            raise LLMError("No ANTHROPIC_API_KEY configured")
        headers = {
            "x-api-key": self.anthropic_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        payload = {
            "model": self.anthropic_model,
            "system": system,
            "max_tokens": max_tokens,
            "messages": messages,
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post("https://api.anthropic.com/v1/messages", json=payload, headers=headers)
        if resp.status_code >= 400:
            raise LLMError(f"Anthropic call failed ({resp.status_code}): {resp.text[:500]}")
        data = resp.json()
        return "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")


def safe_json_parse(text: str) -> dict:
    """LLMs sometimes wrap JSON in prose or code fences; strip and parse defensively."""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        raise LLMError(f"No JSON object found in LLM output: {text[:200]}")
    return json.loads(text[start:end + 1])
