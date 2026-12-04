"""ai-assistant-service: chat endpoint (RAG over Azure Blob documents), transaction explanation with
function calling, prompt management, guardrails, audit log, per-user rate limit, human escalation.
Own stores: Qdrant vector DB + SQLite audit store."""
from __future__ import annotations

import json
import time
from typing import Any, Optional

from fastapi import Depends, FastAPI, Query

from .audit import AuditStore
from .common import (ApiError, CurrentUser, get_correlation_id, get_current_user, install_common, log_event,
                     require_admin, setup_logging)
from .config import settings as S
from .extract import count_tokens
from .guardrails import DISCLAIMER, NOT_FOUND_MESSAGE, InputCheck, check_input, check_output, mask_pii
from .llm import ContentFilteredError, LLMClient, LLMError, Usage
from .prompts import PromptRegistry
from .rag import Ingestor, VectorStore
from .ratelimit import SlidingWindowLimiter
from .schemas import ChatIn, ExplainIn, IngestIn, Overrides, parse_llm_answer
from .tools import TOOLS, execute_tool

logger = setup_logging()
app = FastAPI(title="ai-assistant-service", version="1.0.0")
install_common(app, logger)

llm = LLMClient(S)
store = VectorStore(S.qdrant_url)
audit = AuditStore(S.audit_db_url)
prompts = PromptRegistry(S.prompts_dir)
ingestor = Ingestor(S, llm, store, audit)
limiter = SlidingWindowLimiter(S.rate_limit_per_minute)

ESCALATION_MESSAGE = ("I'm not fully confident about this answer, so I've flagged it for a human advisor. "
                      "A bank representative can confirm the details.")


@app.on_event("startup")
def startup():
    audit.init()
    log_event(logger, "ai_service_started", llm_configured=S.llm_configured, prompts=prompts.active_versions(),
              chunk_size=S.chunk_size, top_k=S.top_k, threshold=S.similarity_threshold, temperature=S.temperature)


class Ctx:
    """Collects everything needed for the audit record and the response."""

    def __init__(self, user: CurrentUser, endpoint: str, params: dict):
        self.user, self.endpoint, self.params = user, endpoint, params
        self.start = time.perf_counter()
        self.usage = Usage()
        self.prompt_id: Optional[str] = None
        self.retrieved: list[dict] = []
        self.top_score: Optional[float] = None
        self.tool_calls: list[dict] = []
        self.pii: dict[str, int] = {}
        self.question_masked = ""

    def respond(self, status: str, answer: str, *, sources: Optional[list] = None, confidence: Optional[float] = None,
                rule: Optional[str] = None, escalation: Optional[dict] = None, extra: Optional[dict] = None) -> dict:
        cost = S.cost_usd(self.usage.prompt_tokens, self.usage.completion_tokens, self.usage.embedding_tokens)
        latency = round((time.perf_counter() - self.start) * 1000, 1)
        escalated = bool(escalation and escalation.get("required"))
        audit.write(user_id=self.user.user_id, correlation_id=get_correlation_id(), endpoint=self.endpoint,
                    prompt_template=self.prompt_id, model_deployment=S.chat_deployment,
                    embedding_deployment=S.embedding_deployment, parameters=self.params,
                    prompt_tokens=self.usage.prompt_tokens, completion_tokens=self.usage.completion_tokens,
                    total_tokens=self.usage.total_tokens, embedding_tokens=self.usage.embedding_tokens,
                    llm_calls=self.usage.llm_calls, estimated_cost_usd=cost, latency_ms=latency,
                    retrieved_sources=self.retrieved, top_score=self.top_score, tool_calls=self.tool_calls,
                    outcome=("escalated_low_confidence" if escalated and status == "answered" else status),
                    guardrail_rule=rule, pii_masked=self.pii, question_masked=self.question_masked,
                    answer_preview_masked=mask_pii(answer or "")[0][:300], confidence=confidence, escalated=escalated)
        body = {
            "status": status, "answer": answer, "sources": sources or [], "confidence": confidence,
            "escalation": escalation or {"required": False},
            "disclaimer": DISCLAIMER,
            "guardrails": {"rule": rule, "pii_masked": self.pii},
            "usage": {**{k: v for k, v in self.usage.as_dict().items()}, "estimated_cost_usd": cost, "latency_ms": latency},
            "prompt_template": self.prompt_id,
            "parameters": self.params,
            "correlation_id": get_correlation_id(),
        }
        if self.user.is_admin:  # retrieval details for experiments (E3/E4 hit rate)
            body["retrieved"] = self.retrieved
        if extra:
            body.update(extra)
        return body


def _rate_limit(user: CurrentUser) -> None:
    ok, retry = limiter.allow(user.user_id)
    if not ok:
        log_event(logger, "ai_rate_limited", user_id=user.user_id)
        raise ApiError(429, "rate_limited", f"AI request limit reached ({S.rate_limit_per_minute}/minute). Retry in {retry}s.")


def _input_guard(ctx: Ctx, text: str) -> InputCheck:
    g = check_input(text, S.max_input_chars)
    if g.status == "pass" and count_tokens(g.masked_text) > S.max_input_tokens:
        g = InputCheck("rejected", "input_too_many_tokens",
                       f"Your question is too long. The limit is {S.max_input_tokens} tokens.", g.masked_text, g.pii)
    ctx.question_masked = g.masked_text or mask_pii((text or "")[: S.max_input_chars])[0]
    ctx.pii = g.pii
    if g.pii:
        log_event(logger, "pii_masked", counts=g.pii)
    if g.status == "blocked":
        log_event(logger, "prompt_injection_blocked", rule=g.rule, user_id=ctx.user.user_id)
    if g.status == "escalated":
        log_event(logger, "human_escalation", reason=g.rule, user_id=ctx.user.user_id)
    return g


@app.get("/health")
def health():
    qdrant = "ok" if store.healthy() else "down"
    return {"status": "ok" if qdrant == "ok" else "degraded", "service": "ai-assistant-service",
            "checks": {"qdrant": qdrant, "azure_openai_configured": S.llm_configured,
                       "azure_blob_configured": bool(S.storage_conn)}}


# --------------------------------------------------------------------------- RAG chat
@app.post("/ai/chat")
def chat(body: ChatIn, user: CurrentUser = Depends(get_current_user)):
    _rate_limit(user)
    ov = body.overrides if (body.overrides and user.is_admin) else Overrides()
    params = {
        "model_type": "reasoning" if S.is_reasoning_model else "standard",
        "temperature": S.temperature if ov.temperature is None else ov.temperature,
        "top_p": S.top_p if ov.top_p is None else ov.top_p,
        "reasoning_effort": ov.reasoning_effort or S.reasoning_effort,
        "max_tokens": ov.max_tokens or S.max_output_tokens,
        "top_k": ov.top_k or S.top_k,
        "similarity_threshold": S.similarity_threshold if ov.similarity_threshold is None else ov.similarity_threshold,
        "collection": ov.collection or S.collection,
        "use_rag": ov.use_rag is not False,
    }
    ctx = Ctx(user, "chat", params)
    g = _input_guard(ctx, body.question)
    if g.status != "pass":
        esc = {"required": True, "reason": g.rule, "message": g.message} if g.status == "escalated" else None
        return ctx.respond(g.status, g.message, rule=g.rule, escalation=esc)

    try:
        if params["use_rag"]:
            vecs, toks = llm.embed([g.masked_text])
            ctx.usage.embedding_tokens += toks
            hits = store.search(params["collection"], vecs[0], params["top_k"])
            ctx.top_score = round(hits[0].score, 4) if hits else None
            passing = [h for h in hits if h.score >= params["similarity_threshold"]]
            ctx.retrieved = [h.source() for h in hits]
            log_event(logger, "retrieval", hits=len(hits), passing=len(passing), top_score=ctx.top_score)
            if not passing:  # nothing relevant -> do NOT call the model to guess
                return ctx.respond("not_found", NOT_FOUND_MESSAGE, rule="below_similarity_threshold")
            tmpl = prompts.get("rag_qa", ov.prompt_version)
            context = "\n\n".join(f"[Source {i}: {h.document} | page {h.page}]\n{h.text}" for i, h in enumerate(passing, 1))
            messages = tmpl.render(context=context, question=g.masked_text)
        else:  # E5 experiment only: model without grounding
            passing = []
            tmpl = prompts.get("model_only")
            messages = tmpl.render(question=g.masked_text)
        ctx.prompt_id = tmpl.id

        res = llm.chat(messages, temperature=params["temperature"], top_p=params["top_p"],
                       max_tokens=params["max_tokens"], json_mode=True, reasoning_effort=params["reasoning_effort"])
        ctx.usage.add_chat(res.usage)
        parsed, err = parse_llm_answer(res.message.content)
        if not parsed:  # one repair attempt, then fail safely
            log_event(logger, "invalid_model_json", error=err)
            repair = messages + [{"role": "assistant", "content": res.message.content or ""},
                                 {"role": "user", "content": "That reply was not valid. Reply ONLY with a JSON object with keys "
                                  "\"answer\" (string), \"sources\" (array of {\"document\", \"page\"}) and \"confidence\" (number 0-1)."}]
            res = llm.chat(repair, temperature=0, top_p=params["top_p"], max_tokens=params["max_tokens"], json_mode=True,
                           reasoning_effort=params["reasoning_effort"])
            ctx.usage.add_chat(res.usage)
            parsed, err = parse_llm_answer(res.message.content)
            if not parsed:
                return ctx.respond("error", "Sorry, I couldn't produce a reliable answer. Please rephrase your question.",
                                   rule=f"invalid_model_output:{err}")
    except ContentFilteredError as e:
        return ctx.respond("content_filtered", "Your request could not be processed because it was flagged by the content safety filter.",
                           rule=e.code)
    except LLMError as e:
        ctx.respond("llm_error", e.message, rule=e.code)
        raise ApiError(e.status, e.code, e.message)

    # Output guardrail: grounding - every source must be one of the retrieved chunks; no source -> no answer
    sources: list[dict] = []
    if params["use_rag"]:
        for s in parsed.sources:
            for h in passing:
                if (s.document == h.document or s.document in h.document) and (s.page in (None, h.page)):
                    src = h.source()
                    if src not in sources:
                        sources.append(src)
                    break
        if not sources:
            return ctx.respond("not_found", NOT_FOUND_MESSAGE, confidence=parsed.confidence, rule="no_valid_source")

    out = check_output(parsed.answer)
    if out.status == "blocked":
        log_event(logger, "output_blocked", rule=out.rule)
        return ctx.respond("blocked", out.text, rule=out.rule)
    if out.pii:
        ctx.pii = {**ctx.pii, **{f"output_{k}": v for k, v in out.pii.items()}}

    escalation = None
    if parsed.confidence < S.low_confidence_threshold:
        escalation = {"required": True, "reason": "low_confidence", "message": ESCALATION_MESSAGE}
        log_event(logger, "human_escalation", reason="low_confidence", confidence=parsed.confidence)
    status = "answered" if params["use_rag"] else "answered_ungrounded"
    return ctx.respond(status, out.text, sources=sources, confidence=parsed.confidence, escalation=escalation)


# --------------------------------------------------------------------------- transaction explanation (function calling)
@app.post("/ai/explain-transactions")
def explain_transactions(body: ExplainIn, user: CurrentUser = Depends(get_current_user)):
    _rate_limit(user)
    params = {"model_type": "reasoning" if S.is_reasoning_model else "standard",
              "temperature": S.explain_temperature, "top_p": S.top_p, "reasoning_effort": S.explain_reasoning_effort,
              "max_tokens": S.explain_max_output_tokens, "account_id": body.account_id, "limit": body.limit}
    ctx = Ctx(user, "explain-transactions", params)
    g = _input_guard(ctx, body.question or f"Explain my last {body.limit} transactions in plain language.")
    if g.status != "pass":
        esc = {"required": True, "reason": g.rule, "message": g.message} if g.status == "escalated" else None
        return ctx.respond(g.status, g.message, rule=g.rule, escalation=esc)

    tmpl = prompts.get("explain_transactions")
    ctx.prompt_id = tmpl.id
    request = g.masked_text + f"\nNumber of transactions to explain: {body.limit}"
    if body.account_id:
        request += f"\nAccount id: {body.account_id}"
    messages: list[dict[str, Any]] = tmpl.render(request=request)
    final = None
    try:
        for round_no in range(4):
            choice = ({"type": "function", "function": {"name": "get_recent_transactions"}}
                      if (round_no == 0 and body.account_id) else "auto")
            res = llm.chat(messages, temperature=params["temperature"], top_p=params["top_p"],
                           max_tokens=params["max_tokens"], tools=TOOLS, tool_choice=choice,
                           reasoning_effort=params["reasoning_effort"])
            ctx.usage.add_chat(res.usage)
            msg = res.message
            if msg.tool_calls:
                messages.append({"role": "assistant", "content": msg.content,
                                 "tool_calls": [{"id": tc.id, "type": "function",
                                                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                                                for tc in msg.tool_calls]})
                for tc in msg.tool_calls:
                    log_event(logger, "tool_call_requested", tool=tc.function.name, arguments=tc.function.arguments)
                    result, trace = execute_tool(tc.function.name, tc.function.arguments, user, S)
                    ctx.tool_calls.append(trace)
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result, default=str)})
                continue
            final = msg.content or ""
            break
    except ContentFilteredError as e:
        return ctx.respond("content_filtered", "This request was flagged by the content safety filter.", rule=e.code)
    except LLMError as e:
        ctx.respond("llm_error", e.message, rule=e.code)
        raise ApiError(e.status, e.code, e.message)

    if final is None:
        return ctx.respond("error", "Sorry, I couldn't complete the explanation. Please try again.", rule="tool_loop_limit",
                           extra={"tool_calls": ctx.tool_calls})
    out = check_output(final)
    if out.status == "blocked":
        return ctx.respond("blocked", out.text, rule=out.rule, extra={"tool_calls": ctx.tool_calls})
    got_data = any(t["tool"] == "get_recent_transactions" and t["outcome"] == "ok" for t in ctx.tool_calls)
    denied = any(t["outcome"] == "access_denied" for t in ctx.tool_calls)
    status = "answered" if got_data else ("refused" if denied else "needs_clarification")
    return ctx.respond(status, out.text, rule="access_denied" if denied else None, extra={"tool_calls": ctx.tool_calls})


# --------------------------------------------------------------------------- ingestion + admin
@app.post("/ai/ingest")
def ingest(body: Optional[IngestIn] = None, admin: CurrentUser = Depends(require_admin)):
    body = body or IngestIn()
    try:
        return ingestor.run(collection=body.collection, chunk_size=body.chunk_size, chunk_overlap=body.chunk_overlap, force=body.force)
    except LLMError as e:
        raise ApiError(e.status, e.code, e.message)
    except RuntimeError as e:
        raise ApiError(503, "ingestion_unavailable", str(e))
    except ValueError as e:
        raise ApiError(400, "invalid_ingest_settings", str(e))


@app.get("/ai/ingest/stats")
def ingest_stats(collection: Optional[str] = None, _: CurrentUser = Depends(require_admin)):
    name = collection or S.collection
    states = audit.ingest_states(name)
    return {"collection": name, "vector_count": store.count(name),
            "documents": [{"document": s.blob_name, "chunks": s.chunk_count, "pages": s.pages, "chunk_size": s.chunk_size,
                           "chunk_overlap": s.chunk_overlap, "etag": s.etag, "ingested_at": s.ingested_at} for s in states.values()],
            "all_collections": store.collections()}


@app.get("/ai/audit")
def audit_log(limit: int = Query(default=20, ge=1, le=500), _: CurrentUser = Depends(require_admin)):
    return audit.recent(limit)


@app.get("/ai/usage/summary")
def usage_summary(_: CurrentUser = Depends(require_admin)):
    return {**audit.usage_summary(), "prices_usd_per_1m_tokens": {
        "input": S.price_input_per_1m, "output": S.price_output_per_1m, "embedding": S.price_embedding_per_1m},
        "note": "Set PRICE_* env vars from the Azure OpenAI pricing page for your deployed model and region."}


@app.get("/ai/config")
def ai_config(_: CurrentUser = Depends(get_current_user)):
    return {"chat_deployment": S.chat_deployment, "embedding_deployment": S.embedding_deployment,
            "api": "azure-foundry-v1" if S.use_v1_api else f"azure-openai {S.aoai_api_version}",
            "reasoning_model": S.is_reasoning_model, "reasoning_effort": S.reasoning_effort,
            "active_prompts": prompts.active_versions(), "available_prompts": prompts.list_all(),
            "rag": {"collection": S.collection, "chunk_size_tokens": S.chunk_size, "chunk_overlap_tokens": S.chunk_overlap,
                    "top_k": S.top_k, "similarity_threshold": S.similarity_threshold},
            "generation": {"temperature": S.temperature, "top_p": S.top_p, "max_output_tokens": S.max_output_tokens,
                           "explain_temperature": S.explain_temperature},
            "limits": {"max_input_chars": S.max_input_chars, "max_input_tokens": S.max_input_tokens,
                       "rate_limit_per_minute": S.rate_limit_per_minute, "low_confidence_threshold": S.low_confidence_threshold}}
