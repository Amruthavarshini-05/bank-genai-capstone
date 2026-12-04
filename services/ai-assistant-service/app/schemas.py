"""Request/response models and validation of the model's structured JSON output."""
from __future__ import annotations

import json
from typing import Any, Optional

from pydantic import BaseModel, Field, ValidationError, field_validator


class Overrides(BaseModel):
    """ADMIN-only experiment knobs (E1-E5). Ignored for customers."""
    temperature: Optional[float] = Field(default=None, ge=0, le=2)          # non-reasoning models only
    reasoning_effort: Optional[str] = Field(default=None, pattern=r"^(minimal|low|medium|high)$")  # gpt-5 / o-series
    top_p: Optional[float] = Field(default=None, gt=0, le=1)
    max_tokens: Optional[int] = Field(default=None, ge=16, le=4000)
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    similarity_threshold: Optional[float] = Field(default=None, ge=0, le=1)
    prompt_version: Optional[str] = None
    collection: Optional[str] = None
    use_rag: Optional[bool] = None


class ChatIn(BaseModel):
    question: str = Field(max_length=20000)
    overrides: Optional[Overrides] = None


class ExplainIn(BaseModel):
    account_id: Optional[int] = None
    limit: int = Field(default=3, ge=1, le=20)
    question: Optional[str] = Field(default=None, max_length=20000)


class IngestIn(BaseModel):
    collection: Optional[str] = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,60}$")
    chunk_size: Optional[int] = Field(default=None, ge=50, le=4000)
    chunk_overlap: Optional[int] = Field(default=None, ge=0, le=1000)
    force: bool = False


class SourceRef(BaseModel):
    document: str
    page: Optional[int] = None


class LLMAnswer(BaseModel):
    """Schema the model must return: {"answer", "sources", "confidence"}."""
    answer: str = Field(min_length=1, max_length=4000)
    sources: list[SourceRef] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1)

    @field_validator("confidence", mode="before")
    @classmethod
    def _coerce(cls, v: Any):
        if isinstance(v, str):
            words = {"high": 0.9, "medium": 0.6, "low": 0.3}
            return words.get(v.strip().lower(), v)
        return v


def parse_llm_answer(content: str) -> tuple[Optional[LLMAnswer], Optional[str]]:
    try:
        return LLMAnswer.model_validate(json.loads(content or "")), None
    except json.JSONDecodeError as e:
        return None, f"invalid_json: {e.msg}"
    except ValidationError as e:
        return None, f"schema_error: {e.errors()[0].get('msg')}"
