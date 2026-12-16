import pytest

from rag_quality_studio.config import redact
from rag_quality_studio.llm import DeepSeekClient, OfflineCacheMiss
from rag_quality_studio.model_under_test import parse_rag_payload, strip_json_fence
from rag_quality_studio.cache import JsonCache, stable_hash

from conftest import make_settings


@pytest.mark.parametrize(
    "raw,expected_refused",
    [
        ('{"answer": "5天", "citations": ["KB-002#s2"], "refused": false, "confidence": 0.9}', False),
        ('```json\n{"answer": "无法确认", "citations": [], "refused": true, "confidence": 0.8}\n```', True),
        ('说明如下：{"answer":"3个月","citations":"KB-001#s3","refused":"false"}', False),
    ],
)
def test_parse_valid_payload_variants(raw, expected_refused):
    payload, err = parse_rag_payload(raw)
    assert err is None and payload is not None
    assert payload.refused is expected_refused
    assert isinstance(payload.citations, list)


@pytest.mark.parametrize("raw", ["not json", "[1,2]", '{"answer": "x", "citations": 5}', ""])
def test_parse_malformed_returns_error_not_exception(raw):
    payload, err = parse_rag_payload(raw)
    assert payload is None
    assert err


def test_strip_fence():
    assert strip_json_fence("```json\n{\"a\":1}\n```") == '{"a":1}'


def test_json_cache_roundtrip(tmp_path):
    c = JsonCache(tmp_path, "x")
    key = stable_hash({"q": "你好"})
    assert c.get(key) is None
    c.set(key, {"answer": 42})
    assert c.get(key) == {"answer": 42}


def test_offline_cache_hit_no_network_and_miss(tmp_path):
    s = make_settings(tmp_path, offline=True)
    client = DeepSeekClient(s, cache_namespace="unit")
    messages = [{"role": "user", "content": "ping"}]
    key = client.make_key(messages, s.model, 0.0, 50, True)
    with pytest.raises(OfflineCacheMiss):
        client.chat(messages, max_tokens=50, json_mode=True)
    client.cache.set(key, {"content": '{"ok":true}', "model": s.model, "prompt_tokens": 3, "completion_tokens": 4})
    r = client.chat(messages, max_tokens=50, json_mode=True)
    assert r.cached is True and r.content == '{"ok":true}'
    assert r.prompt_tokens == 3 and r.completion_tokens == 4
    assert client.network_calls == 0 and client.cache_hits == 1


def test_cache_key_changes_with_prompt_and_model(tmp_path):
    s = make_settings(tmp_path)
    c = DeepSeekClient(s)
    m = [{"role": "user", "content": "a"}]
    assert c.make_key(m, "deepseek-flash", 0.0, 10, True) != c.make_key(m, "deepseek-v4-pro", 0.0, 10, True)
    assert c.make_key(m, "deepseek-flash", 0.0, 10, True) != c.make_key(m, "deepseek-flash", 0.0, 20, True)


def test_redact_hides_secret(tmp_path):
    s = make_settings(tmp_path)
    text = redact("bad request with test-secret-key-never-real", s)
    assert "test-secret-key-never-real" not in text
    assert "[REDACTED]" in text
