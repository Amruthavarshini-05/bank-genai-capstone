"""Azure OpenAI client wrapper: chat + embeddings, token logging, retry with exponential back-off
for 429 / timeouts / 5xx, and graceful handling of content-filter responses."""
from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import openai

from .common import log_event

logger = logging.getLogger("ai-assistant-service.llm")


class LLMError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


class ContentFilteredError(LLMError):
    def __init__(self, message: str = "The request or response was blocked by the Azure OpenAI content filter."):
        super().__init__(400, "content_filtered", message)


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    embedding_tokens: int = 0
    llm_calls: int = 0

    reasoning_tokens: int = 0

    def add_chat(self, u: Any) -> None:
        if u is None:
            return
        details = getattr(u, "completion_tokens_details", None)
        self.reasoning_tokens += (getattr(details, "reasoning_tokens", 0) or 0) if details else 0
        self.prompt_tokens += u.prompt_tokens or 0
        self.completion_tokens += u.completion_tokens or 0
        self.total_tokens += u.total_tokens or 0
        self.llm_calls += 1

    def as_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class ChatResult:
    message: Any
    finish_reason: str
    usage: Any
    latency_ms: float
    raw: Any = field(repr=False, default=None)


def _is_content_filter(exc: Exception) -> bool:
    text = str(exc).lower()
    body = getattr(exc, "body", None) or {}
    code = (getattr(exc, "code", None) or (body.get("code") if isinstance(body, dict) else "") or "").lower()
    return "content_filter" in code or "content_filter" in text or "responsibleaipolicyviolation" in text


def v1_base_url(endpoint: str) -> str:
    base = endpoint.strip().rstrip("/")
    if not base.endswith("/openai/v1"):
        base += "/openai/v1"
    return base + "/"


class LLMClient:
    def __init__(self, settings, client: Any = None, sleep: Callable[[float], None] = time.sleep):
        self.s = settings
        self._client = client
        self._sleep = sleep

    @property
    def client(self):
        if self._client is None:
            if not self.s.llm_configured:
                raise LLMError(503, "llm_not_configured", "Azure OpenAI settings are missing (see .env.example)")
            if self.s.use_v1_api:  # Azure AI Foundry v1 API: https://<resource>.services.ai.azure.com/openai/v1/
                self._client = openai.OpenAI(base_url=v1_base_url(self.s.aoai_endpoint), api_key=self.s.aoai_key,
                                             timeout=self.s.llm_timeout_s, max_retries=0)  # we control retries ourselves
            else:  # classic Azure OpenAI API with a dated api-version
                self._client = openai.AzureOpenAI(azure_endpoint=self.s.aoai_endpoint, api_key=self.s.aoai_key,
                                                  api_version=self.s.aoai_api_version, timeout=self.s.llm_timeout_s,
                                                  max_retries=0)
        return self._client

    def _backoff(self, attempt: int, retry_after: Optional[str]) -> float:
        if retry_after:
            try:
                return min(float(retry_after), 30.0)
            except ValueError:
                pass
        return min(2 ** (attempt - 1), 16) + random.uniform(0, 0.5)

    def _with_retry(self, op: str, fn: Callable[[], Any]) -> Any:
        last: Exception | None = None
        for attempt in range(1, self.s.llm_max_attempts + 1):
            try:
                return fn()
            except openai.RateLimitError as e:  # 429
                last, kind = e, "rate_limited"
                retry_after = e.response.headers.get("retry-after") if getattr(e, "response", None) is not None else None
            except openai.APITimeoutError as e:
                last, kind, retry_after = e, "timeout", None
            except openai.APIConnectionError as e:
                last, kind, retry_after = e, "connection_error", None
            except openai.InternalServerError as e:
                last, kind, retry_after = e, "server_error", None
            except openai.BadRequestError as e:
                if _is_content_filter(e):
                    log_event(logger, "llm_content_filtered", level=logging.WARNING, op=op)
                    raise ContentFilteredError()
                raise LLMError(400, "llm_bad_request", f"Azure OpenAI rejected the request: {str(e)[:200]}")
            except openai.AuthenticationError:
                raise LLMError(503, "llm_auth_failed", "Azure OpenAI authentication failed - check the API key")
            except openai.NotFoundError:
                raise LLMError(503, "llm_deployment_not_found", "Azure OpenAI deployment not found - check deployment names")
            if attempt == self.s.llm_max_attempts:
                break
            wait = self._backoff(attempt, retry_after)
            log_event(logger, "llm_retry", level=logging.WARNING, op=op, attempt=attempt, reason=kind, wait_s=round(wait, 2))
            self._sleep(wait)
        code = "llm_rate_limited" if isinstance(last, openai.RateLimitError) else "llm_unavailable"
        raise LLMError(503 if code == "llm_unavailable" else 429, code, f"Azure OpenAI unavailable after retries ({type(last).__name__})")

    def chat(self, messages: list[dict], *, temperature: float, top_p: float, max_tokens: int,
             json_mode: bool = False, tools: Optional[list] = None, tool_choice: Any = None,
             reasoning_effort: Optional[str] = None) -> ChatResult:
        if self.s.is_reasoning_model:
            # gpt-5 / o-series: no temperature/top_p; max_completion_tokens covers reasoning + visible output
            kwargs: dict[str, Any] = dict(model=self.s.chat_deployment, messages=messages, max_completion_tokens=max_tokens,
                                          reasoning_effort=reasoning_effort or self.s.reasoning_effort)
        else:
            kwargs = dict(model=self.s.chat_deployment, messages=messages, temperature=temperature, top_p=top_p,
                          max_tokens=max_tokens)
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice or "auto"
        start = time.perf_counter()
        resp = self._with_retry("chat", lambda: self.client.chat.completions.create(**kwargs))
        latency = round((time.perf_counter() - start) * 1000, 1)
        choice = resp.choices[0]
        u = resp.usage
        details = getattr(u, "completion_tokens_details", None) if u else None
        reasoning_tokens = getattr(details, "reasoning_tokens", None) if details else None
        log_event(logger, "llm_chat_usage", deployment=self.s.chat_deployment, prompt_tokens=u.prompt_tokens if u else None,
                  completion_tokens=u.completion_tokens if u else None, reasoning_tokens=reasoning_tokens,
                  total_tokens=u.total_tokens if u else None, finish_reason=choice.finish_reason, latency_ms=latency,
                  **({"reasoning_effort": kwargs["reasoning_effort"]} if self.s.is_reasoning_model
                     else {"temperature": temperature, "top_p": top_p}), max_tokens=max_tokens)
        if choice.finish_reason == "length" and not choice.message.content and not choice.message.tool_calls:
            log_event(logger, "llm_output_truncated", level=logging.WARNING,
                      hint="raise MAX_OUTPUT_TOKENS or lower REASONING_EFFORT - reasoning used the whole token budget")
        if choice.finish_reason == "content_filter":
            raise ContentFilteredError()
        return ChatResult(choice.message, choice.finish_reason, u, latency, resp)

    def embed(self, texts: list[str]) -> tuple[list[list[float]], int]:
        resp = self._with_retry("embed", lambda: self.client.embeddings.create(model=self.s.embedding_deployment, input=texts))
        tokens = resp.usage.prompt_tokens if resp.usage else 0
        log_event(logger, "llm_embedding_usage", deployment=self.s.embedding_deployment, inputs=len(texts), tokens=tokens)
        return [d.embedding for d in sorted(resp.data, key=lambda d: d.index)], tokens
