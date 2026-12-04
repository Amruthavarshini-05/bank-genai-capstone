"""Audit store (SQLite on a volume): one row per AI request + ingestion state for de-duplicated re-ingestion.
Only MASKED text is stored - never raw user input."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text, create_engine, func, select
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from .common import log_event

logger = logging.getLogger("ai-assistant-service.audit")


class Base(DeclarativeBase):
    pass


def _now():
    return datetime.now(timezone.utc)


class AuditRecord(Base):
    __tablename__ = "ai_audit"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)
    user_id: Mapped[int] = mapped_column(Integer, index=True)
    correlation_id: Mapped[str] = mapped_column(String(64), index=True)
    endpoint: Mapped[str] = mapped_column(String(40))
    prompt_template: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    model_deployment: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    embedding_deployment: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    parameters_json: Mapped[str] = mapped_column(Text, default="{}")
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0)
    total_tokens: Mapped[int] = mapped_column(Integer, default=0)
    embedding_tokens: Mapped[int] = mapped_column(Integer, default=0)
    llm_calls: Mapped[int] = mapped_column(Integer, default=0)
    estimated_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    retrieved_sources_json: Mapped[str] = mapped_column(Text, default="[]")
    top_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    tool_calls_json: Mapped[str] = mapped_column(Text, default="[]")
    outcome: Mapped[str] = mapped_column(String(30))           # answered | not_found | blocked | refused | escalated | ...
    guardrail_rule: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    pii_masked_json: Mapped[str] = mapped_column(Text, default="{}")
    question_masked: Mapped[str] = mapped_column(Text)
    answer_preview_masked: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    escalated: Mapped[bool] = mapped_column(Boolean, default=False)


class IngestState(Base):
    __tablename__ = "ingest_state"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    collection: Mapped[str] = mapped_column(String(100), index=True)
    blob_name: Mapped[str] = mapped_column(String(300))
    etag: Mapped[str] = mapped_column(String(100))
    chunk_size: Mapped[int] = mapped_column(Integer)
    chunk_overlap: Mapped[int] = mapped_column(Integer)
    chunk_count: Mapped[int] = mapped_column(Integer)
    pages: Mapped[int] = mapped_column(Integer)
    ingested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class AuditStore:
    def __init__(self, url: str):
        args = {"check_same_thread": False} if url.startswith("sqlite") else {}
        self.engine = create_engine(url, connect_args=args)
        self.Session = sessionmaker(bind=self.engine, expire_on_commit=False)

    def init(self):
        Base.metadata.create_all(self.engine)

    def write(self, **fields: Any) -> None:
        for key in ("parameters", "retrieved_sources", "tool_calls", "pii_masked"):
            if key in fields:
                fields[f"{key}_json"] = json.dumps(fields.pop(key), default=str)
        rec = AuditRecord(**fields)
        with self.Session() as db:
            db.add(rec)
            db.commit()
        # The same record also goes to stdout (JSON) so it appears in `docker compose logs`
        log_event(logger, "ai_audit", **{k: v for k, v in fields.items() if k not in ("question_masked", "answer_preview_masked")})

    def recent(self, limit: int = 50) -> list[dict]:
        with self.Session() as db:
            rows = db.scalars(select(AuditRecord).order_by(AuditRecord.id.desc()).limit(limit)).all()
        out = []
        for r in rows:
            d = {c.name: getattr(r, c.name) for c in AuditRecord.__table__.columns}
            for key in ("parameters", "retrieved_sources", "tool_calls", "pii_masked"):
                d[key] = json.loads(d.pop(f"{key}_json") or "null")
            out.append(d)
        return out

    def usage_summary(self) -> dict:
        with self.Session() as db:
            row = db.execute(select(func.count(AuditRecord.id), func.sum(AuditRecord.prompt_tokens),
                                    func.sum(AuditRecord.completion_tokens), func.sum(AuditRecord.embedding_tokens),
                                    func.sum(AuditRecord.estimated_cost_usd), func.avg(AuditRecord.latency_ms))
                             .where(AuditRecord.endpoint.in_(["chat", "explain-transactions"]))).one()
            by_outcome = dict(db.execute(select(AuditRecord.outcome, func.count()).group_by(AuditRecord.outcome)).all())
        n, p, c, e, cost, lat = (row[0] or 0, row[1] or 0, row[2] or 0, row[3] or 0, row[4] or 0.0, row[5] or 0.0)
        return {"questions": n, "prompt_tokens": p, "completion_tokens": c, "embedding_tokens": e,
                "avg_prompt_tokens": round(p / n, 1) if n else 0, "avg_completion_tokens": round(c / n, 1) if n else 0,
                "total_cost_usd": round(cost, 6), "avg_cost_per_question_usd": round(cost / n, 8) if n else 0,
                "estimated_cost_per_1000_questions_usd": round(cost / n * 1000, 4) if n else 0,
                "avg_latency_ms": round(lat, 1), "by_outcome": by_outcome}

    # ---------------- ingestion state
    def ingest_states(self, collection: str) -> dict[str, IngestState]:
        with self.Session() as db:
            return {s.blob_name: s for s in db.scalars(select(IngestState).where(IngestState.collection == collection))}

    def save_ingest_state(self, collection: str, blob_name: str, **values) -> None:
        with self.Session() as db:
            s = db.scalar(select(IngestState).where(IngestState.collection == collection, IngestState.blob_name == blob_name))
            if not s:
                s = IngestState(collection=collection, blob_name=blob_name, **values)
                db.add(s)
            else:
                for k, v in values.items():
                    setattr(s, k, v)
                s.ingested_at = _now()
            db.commit()

    def delete_ingest_state(self, collection: str, blob_name: str) -> None:
        with self.Session() as db:
            s = db.scalar(select(IngestState).where(IngestState.collection == collection, IngestState.blob_name == blob_name))
            if s:
                db.delete(s)
                db.commit()
