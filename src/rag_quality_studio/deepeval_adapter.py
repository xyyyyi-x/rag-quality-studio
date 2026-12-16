from __future__ import annotations

import os

# Privacy / quiet CLI before importing DeepEval internals.
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
os.environ.setdefault("DEEPEVAL_UPDATE_WARNING_OPT_OUT", "YES")
os.environ.setdefault("DEEPEVAL_DISABLE_PROGRESS_BAR", "YES")

import asyncio
import json
from typing import Any

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
)
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase
from openai import OpenAI

from .config import Settings, get_settings, redact
from .llm import DeepSeekClient
from .model_under_test import strip_json_fence


class DeepSeekFlashEvalModel(DeepEvalBaseLLM):
    """Downstream DeepEval model adapter for DeepSeek's OpenAI-compatible API.

    DeepEval 4.3.7 ships a DeepSeekModel with a fixed price/model table that does
    not include the current `deepseek-flash` id. This adapter reuses the same
    public DeepEvalBaseLLM contract while routing through our cached, retrying
    client and supporting the live model id reported by /models.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        client: DeepSeekClient | None = None,
    ):
        self._settings = settings or get_settings()
        self._model_name = model or self._settings.effective_judge_model
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.client = client or DeepSeekClient(self._settings)
        self.api_key = self._settings.require_api_key()
        super().__init__(model=self._model_name)

    def load_model(self, async_mode: bool = False):
        # Public contract requires a loaded backend. Generation itself is routed
        # through our resilient client; return a real SDK client for compatibility.
        return OpenAI(
            api_key=self._settings.require_api_key(),
            base_url=self._settings.base_url,
            timeout=90.0,
            max_retries=0,
        )

    def generate(self, prompt: str, schema: Any = None, audio: Any = None):
        # DeepSeek occasionally returns an empty/truncated or non-JSON body even
        # when response_format=json_object. A judge parse error must not silently
        # become a zero score. Repair with a new prompt/key (so a cached invalid
        # response is not played back forever) up to three schema attempts.
        attempts = 3 if schema is not None else 1
        last_error: Exception | None = None
        last_content = ""
        for attempt in range(attempts):
            content_prompt = prompt
            if attempt:
                last_content = last_content[:240]
                content_prompt = (
                    prompt
                    + f"\n\n[格式修复请求 #{attempt}] 你上一次的输出为空或不是合法JSON，不能通过所需JSON schema校验。"
                    + f"不要输出Markdown围栏、解释或额外文字；只输出一个符合schema的JSON对象。上次输出片段：{last_content!r}"
                )
            response = self.client.chat(
                [{"role": "user", "content": content_prompt}],
                model=self._model_name,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                json_mode=schema is not None,
                timeout=90.0,
                max_retries=4,
            )
            cost = response.estimated_cost
            if schema is None:
                return response.content, cost
            try:
                text = strip_json_fence(response.content)
                if not text:
                    raise ValueError("empty judge response")
                data = json.loads(text)
                return schema.model_validate(data), cost
            except Exception as exc:
                last_error = exc
                last_content = response.content or ""
        raise ValueError(f"Judge JSON schema validation failed after {attempts} attempts: {type(last_error).__name__}: {last_error}")

    async def a_generate(self, prompt: str, schema: Any = None, audio: Any = None):
        # The underlying client is deliberately synchronous + disk-cached. Run it
        # in a worker thread so async DeepEval callers remain non-blocking.
        return await asyncio.to_thread(self.generate, prompt, schema, audio)

    def get_model_name(self) -> str:
        return f"{self._model_name} (RAG Quality Studio adapter)"


NATIVE_METRIC_SPECS: dict[str, tuple[type, float]] = {
    "faithfulness": (FaithfulnessMetric, 0.75),
    "answer_relevancy": (AnswerRelevancyMetric, 0.70),
    "contextual_precision": (ContextualPrecisionMetric, 0.70),
    "contextual_recall": (ContextualRecallMetric, 0.70),
}


def build_native_metric(key: str, model: DeepSeekFlashEvalModel):
    cls, threshold = NATIVE_METRIC_SPECS[key]
    return cls(threshold=threshold, model=model, include_reason=True, async_mode=False)


def evaluate_native_metrics(
    test_case: LLMTestCase,
    model: DeepSeekFlashEvalModel,
    keys: list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Measure DeepEval's upstream RAG metrics and isolate per-metric failures."""
    out: dict[str, dict[str, Any]] = {}
    for key in keys or list(NATIVE_METRIC_SPECS):
        threshold = NATIVE_METRIC_SPECS[key][1]
        try:
            metric = build_native_metric(key, model)
            try:
                score = metric.measure(test_case, _show_indicator=False)
            except TypeError:
                score = metric.measure(test_case)
            reason = getattr(metric, "reason", "") or ""
            out[key] = {
                "score": float(score),
                "success": bool(getattr(metric, "success", float(score) >= threshold)),
                "threshold": threshold,
                "reason": redact(str(reason), model._settings),
                "error": None,
            }
        except Exception as exc:  # preserve partial evaluation results
            out[key] = {
                "score": None,
                "success": False,
                "threshold": threshold,
                "reason": "",
                "error": redact(f"{type(exc).__name__}: {exc}", model._settings)[:600],
            }
    return out
