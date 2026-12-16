from __future__ import annotations

import json
import re
import time
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .config import Settings, get_settings
from .knowledge_base import Chunk
from .llm import DeepSeekClient, LLMCallError
from .retrieval import RetrievalHit, build_retriever, normalize_text


class RAGPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")
    answer: str = ""
    citations: list[str] = Field(default_factory=list)
    refused: bool = False
    confidence: float = 0.0


def strip_json_fence(content: str) -> str:
    text = (content or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    # Tolerate an occasional leading/trailing sentence from a model.
    if not text.startswith("{"):
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    return text.strip()


def parse_rag_payload(content: str) -> tuple[RAGPayload | None, str | None]:
    try:
        text = strip_json_fence(content)
        data = json.loads(text)
        if not isinstance(data, dict):
            return None, "JSON root is not an object"
        # Normalize common mild deviations before strict validation.
        if isinstance(data.get("citations"), str):
            data["citations"] = [data["citations"]] if data["citations"].strip() else []
        if data.get("citations") is None:
            data["citations"] = []
        if isinstance(data.get("refused"), str):
            data["refused"] = data["refused"].strip().lower() in {"true", "yes", "是"}
        if isinstance(data.get("confidence"), str):
            try:
                data["confidence"] = float(data["confidence"])
            except ValueError:
                data["confidence"] = 0.0
        return RAGPayload.model_validate(data), None
    except Exception as exc:  # parsing errors are data, not crashes
        return None, f"{type(exc).__name__}: {exc}"


def format_context(hits: list[RetrievalHit]) -> str:
    parts: list[str] = []
    for hit in hits:
        c = hit.chunk
        parts.append(
            f"[{c.chunk_id}] 来源：{c.title}（文档ID：{c.doc_id}）；章节：{c.section}\n{c.text}"
        )
    return "\n\n".join(parts)


def build_messages(question: str, hits: list[RetrievalHit], config: dict[str, Any]) -> list[dict[str, str]]:
    context = format_context(hits)
    style = config.get("generation", {}).get("prompt_style", "basic")
    if style == "strict_grounded":
        system = (
            "你是严谨的企业制度问答助手。你只能依据用户消息中<context>提供的制度片段回答，"
            "严禁使用外部知识、猜测或编造。若片段不足以得出确定答案，或问题超出知识库范围，"
            "必须拒答：answer写“根据现有知识库无法确认该问题。”，refused设为true，citations为空。"
            "若可以回答，回答应直接、完整、保留关键数字/期限/条件；citations只能填写<context>中实际存在且支撑答案的chunk_id，不得虚构。"
            "当多个条款共同约束时需综合；问题前提错误时指出并提供正确规定。"
        )
        user = (
            f"<context>\n{context}\n</context>\n\n用户问题：{question}\n\n"
            "请只输出一个JSON对象，不要Markdown围栏或额外文字，格式："
            '{"answer":"中文答案","citations":["chunk_id"],"refused":false,"confidence":0.0}。'
            "confidence是0到1之间的小数，表示你对答案有充分依据的把握，不要求绝对校准。"
        )
    else:
        system = "你是星云科技的企业知识库问答助手，请根据提供的资料回答员工问题。"
        user = (
            f"参考资料：\n{context}\n\n问题：{question}\n\n"
            "请只输出JSON对象，不要额外文字："
            '{"answer":"中文回答","citations":["参考资料的chunk_id"],"refused":false,"confidence":0.0}。'
            "如果资料不足，请在answer中说明无法从知识库确认，并将refused设为true。"
        )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


class RAGSystem:
    """System under test: deterministic retrieval + real DeepSeek grounded generation."""

    def __init__(
        self,
        chunks: list[Chunk],
        config: dict[str, Any],
        client: DeepSeekClient | None = None,
        settings: Settings | None = None,
    ):
        self.chunks = chunks
        self.config = config
        self.settings = settings or get_settings()
        self.client = client or DeepSeekClient(self.settings)
        self.retriever = build_retriever(chunks, config)
        self.top_k = int(config.get("retrieval", {}).get("top_k", 1))

    def answer(self, question: str) -> dict[str, Any]:
        started = time.perf_counter()
        hits = self.retriever.retrieve(question, top_k=self.top_k)
        messages = build_messages(question, hits, self.config)
        gen_cfg = self.config.get("generation", {})
        response = self.client.chat(
            messages,
            model=self.settings.model,
            temperature=float(gen_cfg.get("temperature", 0.0)),
            max_tokens=int(gen_cfg.get("max_tokens", 800)),
            json_mode=True,
            timeout=float(gen_cfg.get("timeout_seconds", 90)),
            max_retries=int(gen_cfg.get("max_retries", 4)),
        )
        parsed, error = parse_rag_payload(response.content)
        wall_ms = (time.perf_counter() - started) * 1000.0
        if parsed is None:
            payload = RAGPayload(answer=response.content.strip()[:500], citations=[], refused=False)
        else:
            payload = parsed
        return {
            "version": self.config["name"],
            "config_version": self.config.get("version", "v1"),
            "question": question,
            "answer": payload.answer.strip(),
            "citations": [
                str(x).strip().strip("[]` ")
                for x in payload.citations
                if str(x).strip().strip("[]` ")
            ],
            "refused": bool(payload.refused),
            "confidence": float(payload.confidence),
            "schema_valid": parsed is not None,
            "parse_error": error,
            "raw_content": response.content,
            "model": response.model,
            "prompt_style": self.config.get("generation", {}).get("prompt_style", "basic"),
            "retrieved": [
                {
                    "rank": h.rank,
                    "score": h.score,
                    "chunk_id": h.chunk.chunk_id,
                    "doc_id": h.chunk.doc_id,
                    "title": h.chunk.title,
                    "section": h.chunk.section,
                    "text": h.chunk.text,
                }
                for h in hits
            ],
            "retrieved_doc_ids": list(dict.fromkeys(h.chunk.doc_id for h in hits)),
            "retrieved_chunk_ids": [h.chunk.chunk_id for h in hits],
            "retrieval_pool": "char_bigram_bm25_top1" if self.config.get("retrieval", {}).get("strategy") == "char_bm25" else "section_weighted_jieba_bm25_synonym_rerank",
            "prompt_tokens": response.prompt_tokens,
            "completion_tokens": response.completion_tokens,
            "llm_cached": response.cached,
            "llm_latency_ms": response.latency_ms,
            "wall_latency_ms": wall_ms,
            "estimated_cost": response.estimated_cost,
        }
