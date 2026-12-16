import pytest
from pydantic import BaseModel

from rag_quality_studio.deepeval_adapter import DeepSeekFlashEvalModel
from rag_quality_studio.llm import LLMResponse

from conftest import make_settings


class Verdict(BaseModel):
    verdict: str
    reason: str


class FakeClient:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def chat(self, messages, **kwargs):
        self.calls.append({"messages": messages, **kwargs})
        content = self.outputs.pop(0)
        return LLMResponse(content=content, model="deepseek-flash", prompt_tokens=10, completion_tokens=5, latency_ms=1.0)


def test_adapter_repairs_invalid_judge_json(tmp_path):
    model = DeepSeekFlashEvalModel(settings=make_settings(tmp_path, offline=False))
    fake = FakeClient(["", '```json\n{"verdict":"yes","reason":"supported"}\n```'])
    model.client = fake
    result, cost = model.generate("judge this answer", schema=Verdict)
    assert isinstance(result, Verdict)
    assert result.verdict == "yes"
    assert len(fake.calls) == 2
    assert "格式修复请求 #1" in fake.calls[1]["messages"][0]["content"]
    assert fake.calls[0]["json_mode"] is True
    assert cost == 0.0


def test_adapter_gives_up_after_three_invalid_schema_responses(tmp_path):
    model = DeepSeekFlashEvalModel(settings=make_settings(tmp_path, offline=False))
    fake = FakeClient(['{"verdict":"yes"}', 'not json', '[1,2,3]'])
    model.client = fake
    with pytest.raises(ValueError, match="after 3 attempts"):
        model.generate("judge this answer", schema=Verdict)
    assert len(fake.calls) == 3
    # each repair uses a new prompt/key; cached invalid outputs are not replayed forever
    assert fake.calls[1]["messages"][0]["content"] != fake.calls[2]["messages"][0]["content"]


def test_adapter_plain_text_generation_not_retried(tmp_path):
    model = DeepSeekFlashEvalModel(settings=make_settings(tmp_path, offline=False))
    fake = FakeClient(["plain answer"])
    model.client = fake
    out, cost = model.generate("hello")
    assert out == "plain answer" and cost == 0.0 and len(fake.calls) == 1
