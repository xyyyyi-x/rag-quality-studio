from __future__ import annotations

import time
from dataclasses import dataclass, asdict
from typing import Any

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
    RateLimitError,
)

from .cache import JsonCache, stable_hash
from .config import Settings, get_settings, redact


class OfflineCacheMiss(RuntimeError):
    pass


class LLMCallError(RuntimeError):
    pass


@dataclass
class LLMResponse:
    content: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    cached: bool = False
    estimated_cost: float = 0.0
    attempts: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DeepSeekClient:
    """Small resilient OpenAI-compatible client with disk cache and sanitized errors."""

    def __init__(self, settings: Settings | None = None, cache_namespace: str = "llm"):
        self.settings = settings or get_settings()
        self.cache = JsonCache(self.settings.cache_dir, cache_namespace)
        self.call_count = 0
        self.cache_hits = 0
        self.network_calls = 0
        self.retry_count = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def _client(self, timeout: float) -> OpenAI:
        return OpenAI(
            api_key=self.settings.require_api_key(),
            base_url=self.settings.base_url,
            timeout=timeout,
            max_retries=0,
        )

    def make_key(
        self,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> str:
        return stable_hash(
            {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "response_format": "json_object" if json_mode else "text",
            }
        )

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1200,
        json_mode: bool = False,
        timeout: float = 90.0,
        max_retries: int = 4,
    ) -> LLMResponse:
        model = model or self.settings.model
        key = self.make_key(messages, model, temperature, max_tokens, json_mode)
        cached = self.cache.get(key)
        if cached is not None:
            self.call_count += 1
            self.cache_hits += 1
            return LLMResponse(
                content=cached["content"],
                model=cached.get("model", model),
                prompt_tokens=int(cached.get("prompt_tokens", 0)),
                completion_tokens=int(cached.get("completion_tokens", 0)),
                latency_ms=0.0,
                cached=True,
                estimated_cost=0.0,
                attempts=0,
            )
        if self.settings.offline:
            raise OfflineCacheMiss(f"Offline cache miss for model={model}, key={key[:12]}")

        client = self._client(timeout)
        last_error: Exception | None = None
        for attempt in range(1, max_retries + 2):
            started = time.perf_counter()
            try:
                kwargs: dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }
                if json_mode:
                    kwargs["response_format"] = {"type": "json_object"}
                response = client.chat.completions.create(**kwargs)
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                content = response.choices[0].message.content or ""
                usage = response.usage
                prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
                completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
                cost = self.settings.estimated_cost(prompt_tokens, completion_tokens)
                record = {
                    "content": content,
                    "model": response.model or model,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                }
                self.cache.set(key, record)
                self.call_count += 1
                self.network_calls += 1
                self.prompt_tokens += prompt_tokens
                self.completion_tokens += completion_tokens
                return LLMResponse(
                    content=content,
                    model=response.model or model,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    latency_ms=elapsed_ms,
                    cached=False,
                    estimated_cost=cost,
                    attempts=attempt,
                )
            except (RateLimitError, APITimeoutError, APIConnectionError) as exc:
                last_error = exc
            except APIStatusError as exc:
                last_error = exc
                # bad request/auth/payment should not be retried blindly
                if exc.status_code not in {408, 409, 425, 429, 500, 502, 503, 504}:
                    break
            except Exception as exc:  # defensive: never leak raw secrets in errors
                last_error = exc
            if attempt <= max_retries:
                self.retry_count += 1
                time.sleep(min(2 ** (attempt - 1), 8))
        message = redact(str(last_error), self.settings)
        raise LLMCallError(f"DeepSeek request failed after {max_retries + 1} attempt(s): {message}") from None
