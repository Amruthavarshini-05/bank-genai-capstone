"""Error-handling tests for the Azure OpenAI wrapper: 429 retry with back-off, timeouts, content filter."""
from types import SimpleNamespace

import httpx
import openai
import pytest

from app.config import Settings
from app.llm import ContentFilteredError, LLMClient, LLMError

REQ = httpx.Request("POST", "https://example.openai.azure.com/openai/deployments/x/chat/completions")


def _resp(status, headers=None, body=None):
    return httpx.Response(status, request=REQ, headers=headers or {}, json=body or {"error": {"message": "x"}})


def _ok(content='{"answer":"a","sources":[],"confidence":0.9}', finish="stop"):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=None), finish_reason=finish)],
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20, total_tokens=120))


class FakeCompletions:
    def __init__(self, outcomes):
        self.outcomes, self.calls = list(outcomes), 0

    def create(self, **kwargs):
        self.calls += 1
        o = self.outcomes.pop(0)
        if isinstance(o, Exception):
            raise o
        return o


def make(outcomes, attempts=4):
    s = Settings()
    s.llm_max_attempts = attempts
    comp = FakeCompletions(outcomes)
    fake = SimpleNamespace(chat=SimpleNamespace(completions=comp))
    sleeps = []
    return LLMClient(s, client=fake, sleep=sleeps.append), comp, sleeps


def chat(c):
    return c.chat([{"role": "user", "content": "hi"}], temperature=0.2, top_p=0.9, max_tokens=50)


def test_429_then_success_retries_with_retry_after():
    rl = openai.RateLimitError("rate limited", response=_resp(429, {"retry-after": "2"}), body=None)
    c, comp, sleeps = make([rl, _ok()])
    res = chat(c)
    assert comp.calls == 2 and sleeps == [2.0]
    assert res.usage.total_tokens == 120


def test_timeout_then_success_uses_exponential_backoff():
    c, comp, sleeps = make([openai.APITimeoutError(request=REQ), openai.APITimeoutError(request=REQ), _ok()])
    chat(c)
    assert comp.calls == 3 and len(sleeps) == 2 and sleeps[1] > sleeps[0]


def test_gives_up_after_max_attempts():
    c, comp, _ = make([openai.APITimeoutError(request=REQ)] * 3, attempts=3)
    with pytest.raises(LLMError) as e:
        chat(c)
    assert e.value.code == "llm_unavailable" and comp.calls == 3


def test_persistent_429_returns_rate_limited():
    rl = openai.RateLimitError("rate limited", response=_resp(429), body=None)
    c, _, _ = make([rl, rl], attempts=2)
    with pytest.raises(LLMError) as e:
        chat(c)
    assert e.value.status == 429


def test_content_filter_on_prompt_is_not_retried():
    err = openai.BadRequestError("content_filter", response=_resp(400, body={"error": {"code": "content_filter"}}),
                                 body={"code": "content_filter"})
    c, comp, _ = make([err])
    with pytest.raises(ContentFilteredError):
        chat(c)
    assert comp.calls == 1


def test_content_filter_on_completion():
    c, _, _ = make([_ok(content=None, finish="content_filter")])
    with pytest.raises(ContentFilteredError):
        chat(c)


def test_reasoning_model_uses_reasoning_params_and_v1_endpoint():
    from app.llm import v1_base_url
    s = Settings()
    s.chat_deployment, s.reasoning_model_setting, s.reasoning_effort = "gpt-5-mini", "auto", "low"
    assert s.is_reasoning_model
    comp = FakeCompletions([_ok()])
    c = LLMClient(s, client=SimpleNamespace(chat=SimpleNamespace(completions=comp)), sleep=lambda _: None)
    captured = {}
    orig = comp.create
    comp.create = lambda **kw: (captured.update(kw), orig(**kw))[1]
    c.chat([{"role": "user", "content": "hi"}], temperature=0.2, top_p=0.9, max_tokens=2000, reasoning_effort="minimal")
    assert "temperature" not in captured and "top_p" not in captured and "max_tokens" not in captured
    assert captured["max_completion_tokens"] == 2000 and captured["reasoning_effort"] == "minimal"
    assert v1_base_url("https://x.services.ai.azure.com/openai/v1") == "https://x.services.ai.azure.com/openai/v1/"
    assert v1_base_url("https://x.services.ai.azure.com/") == "https://x.services.ai.azure.com/openai/v1/"


def test_standard_model_uses_temperature():
    s = Settings()
    s.chat_deployment, s.reasoning_model_setting = "gpt-4.1-mini", "auto"
    assert not s.is_reasoning_model
    s.chat_deployment = "gpt-5-chat"
    assert not s.is_reasoning_model
