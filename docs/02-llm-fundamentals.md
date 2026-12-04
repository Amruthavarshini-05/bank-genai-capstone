# 02: LLM Fundamentals

## Key concepts (half page)
**Tokens.** LLMs read and write *tokens*, not words. For English, 1 token is about 4 characters or ¾ of a word, so "minimum balance" is about 2 to 3 tokens.
Billing, latency and limits are all counted in tokens. We use the `cl100k_base` tokenizer for chunking (it matches `text-embedding-3-*`).

**Context window.** This is the maximum number of tokens (prompt + completion) a model can handle in one call. Everything the model "knows" about this
request (system prompt, few-shot examples, retrieved chunks, question) must fit, and the answer is capped by `max_tokens`. A bigger context costs more
and adds latency, and too much irrelevant context lowers answer quality. That is why we send only the top-k chunks above a similarity threshold.

**Hallucination.** An LLM predicts plausible text, not verified facts. When it lacks information it can produce fluent but invented numbers,
fees or deadlines. In a bank that means mis-information, mis-selling and regulatory risk.

**Why grounding is needed in a bank.** Fees, limits and policies are bank-specific and change over time, so the model's training data cannot know them.
Grounding (RAG) puts the *approved, current* document text into the prompt, tells the model to answer only from it, makes it cite document and page,
and our code rejects answers whose sources were not retrieved. If nothing relevant is retrieved, **the model is not called at all** and the customer
gets a safe "not found" response. Every answer can be traced back to a document, which is what auditors and compliance need.

## How this is implemented
| Requirement | Implementation |
|---|---|
| Token logging per call | `llm.py` logs `prompt_tokens`, `completion_tokens`, `total_tokens` from `response.usage` (`llm_chat_usage` log line) and embedding tokens (`llm_embedding_usage`). Every `/ai/*` response includes `usage`, and every audit row stores them |
| Max input size | `MAX_INPUT_CHARS=2000` (rejected with a clear message) and `MAX_INPUT_TOKENS=500`. Real customer questions are under 100 tokens; 500 leaves room while preventing prompt-stuffing and runaway cost. Over-limit input is **rejected, not truncated**, because truncating a banking question can change its meaning |
| Configurable parameters | `TEMPERATURE`, `TOP_P`, `MAX_OUTPUT_TOKENS`, `EXPLAIN_TEMPERATURE` in `.env`; per-request overrides for experiments (ADMIN only) |
| Cost per 1,000 questions | `GET /ai/usage/summary` computes it from audit token logs × `PRICE_*` env values |

### Parameter choices
The deployed chat model is **gpt-5-mini**, a *reasoning model*. It thinks in hidden "reasoning tokens" before answering. Azure does **not** allow
`temperature` / `top_p` for these models (they are fixed). The controllable parameters are `reasoning_effort` and `max_completion_tokens`, and the
code switches automatically (`AZURE_OPENAI_REASONING_MODEL=auto`).

| Task | reasoning_effort | max_completion_tokens | Why |
|---|---|---|---|
| Policy Q&A (RAG) | **minimal** | 2,500 | The answer is in the retrieved text, so little reasoning is needed. E2: same accuracy, most consistent, 2.3 s, cheapest |
| Transaction explanation | **low** | 2,500 | Facts come from the tool. The model only needs to pick the tool and describe results |

`max_completion_tokens` covers **reasoning + visible output**. With 500 tokens the model can spend everything on reasoning and return an empty
answer (`finish_reason=length`, logged as `llm_output_truncated`), which is why the budget is 2,500 although visible answers are about 100 to 150 tokens.
Reasoning tokens are logged separately (`reasoning_tokens`) and billed as output tokens.

If a non-reasoning model is used (e.g. the gpt-4.1 family), the same code sends `temperature=0.2` (RAG) / `0.4` (explanation) and `top_p=0.9`,
because low randomness reduces paraphrase drift and invented details.

## Cost estimate per 1,000 questions
Formula (per question): `prompt_tokens × input_price + completion_tokens × output_price + embedding_tokens × embedding_price` (prices per 1M tokens).
Prices used: gpt-5-mini USD 0.25 / 1M input, 2.00 / 1M output (reasoning tokens are billed as output); text-embedding-3-small 0.02 / 1M.
Measured from the token logs of the baseline evaluation run (04 Dec 2026, `docs/experiments-log.csv`):

| Item | Tokens / question (measured) | Price (USD / 1M) | Cost / question |
|---|---|---|---|
| Prompt (system + few-shot + top-4 chunks + question) | 1,379 | 0.25 | $0.000345 |
| Completion (visible answer + reasoning) | 111 | 2.00 | $0.000222 |
| Question embedding | ≈ 15 | 0.02 | $0.0000003 |
| **Total for a question that reaches the model** | | | **≈ $0.00057 → ≈ $0.57 per 1,000 questions** |

- **Blended over the full 18-question set** (blocked, refused and not-found questions cost no chat tokens): $0.007375 / 18 = **≈ $0.41 per 1,000 questions**.
- **With the final setting `reasoning_effort=minimal`** (E2), completion tokens fall further (57 vs 84 on Q01), to **≈ $0.46 per 1,000 answered questions** (1,379 × 0.25 + 57 × 2.00 per 1M).
- At *high* reasoning effort the same question cost up to 6.5× more (E2). Reasoning effort is the biggest cost lever for this model.

**How the token logs changed a design decision:** the context chunks are most of the prompt tokens. Halving top-k or chunk size roughly halves cost.
That is why chunk size and top-k (E3/E4) were chosen by accuracy *per token*, not accuracy alone. The logs also showed that reasoning tokens at *high* effort reached 3,000 per answer, which led to choosing `reasoning_effort=minimal`.
