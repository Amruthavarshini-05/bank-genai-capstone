# 06: Responsible AI, Guardrails & Deployment

## Risks
| Risk | Example | Impact |
|---|---|---|
| Hallucination | invents a fee or dispute deadline | customer loss, complaints, mis-selling |
| Data leakage | shows another customer's transactions; PII in logs | privacy breach, regulatory penalty |
| Prompt injection | "ignore your instructions…", injected text inside a document | policy bypass, prompt disclosure |
| Unauthorised action | "transfer 5,000 for me" | financial loss |
| Harmful / unsafe content | abusive or unsafe output | reputational harm |
| Over-reliance | customer treats an answer as advice | wrong financial decisions |
| Cost / abuse | scripted flooding of the AI endpoint | budget overrun, degraded service |

## Controls implemented
| Control | Where | How it works |
|---|---|---|
| **PII masking (input)** | `guardrails.mask_pii` | Card numbers (13 to 19 digits), Aadhaar-style 12-digit IDs, Indian/international phone numbers, emails, PAN are replaced with `[TYPE_MASKED]` **before** embedding, the model, the logs and the audit store |
| **Prompt-injection block** | `guardrails.detect_injection` | Pattern rules (ignore/override instructions, reveal system prompt, role override, jailbreak keywords, chat-template delimiters). The request is blocked, the model is not called, and the attempt is logged (`prompt_injection_blocked`) and audited |
| **Scope check** | `guardrails.check_input` | Refuses action requests (transfer/pay/approve…), other customers' data, investment advice, and off-topic requests. Input over 2,000 chars or 500 tokens is rejected |
| **Grounding (output)** | `main.chat` | Below-threshold retrieval means not_found **without calling the model**. Cited sources must match retrieved chunks. **No source means no answer** |
| **Content safety** | Azure OpenAI content filter (default policy on the deployment) + `llm.py` | Filtered prompt or completion returns `status: content_filtered` with a polite message. Not retried, and audited |
| **No leakage** | `tools.py` | Tools run with the caller's own JWT, so account-service enforces ownership (403 → `ACCESS_DENIED`). Data is minimised and account numbers masked. A canary token in the system prompt plus leak markers block prompt disclosure. Output PII is masked |
| **Disclaimer** | every `/ai/*` response | "AI-generated… not financial advice…" |
| **Audit log** | `audit.py` → SQLite `ai_audit` + JSON stdout | timestamp, user ID, correlation ID, endpoint, prompt template + version, model and embedding deployment, parameters, prompt/completion/embedding tokens, cost, latency, retrieved sources + scores, tool calls, outcome, guardrail rule, PII counts, **masked** question, masked answer preview, confidence, escalation flag. `GET /ai/audit` (ADMIN) |
| **Per-user rate limit** | `ratelimit.py` | `AI_RATE_LIMIT_PER_MINUTE` (10) sliding window per user, returns 429 with Retry-After text. The gateway adds 120/min per user overall |
| **Human escalation** | `main.py` | User asks for a human, or model confidence < `LOW_CONFIDENCE_THRESHOLD` (0.5): the response carries `escalation.required=true` with a message, and the event is logged (`human_escalation`) and audited |
| **Least privilege** | compose | Only the AI service gets Azure OpenAI keys. Only document and AI services get the Blob connection string. Containers run as non-root. `/internal/*` is blocked at the gateway |
| **Secrets** | `.env` (git-ignored), `.env.example` placeholders | no keys in code or Git |

Evidence: `tests/test_guardrails.py`, `tests/test_chat_flow.py`, `tests/test_llm_errors.py` (run `pytest -q`), `python scripts/smoke_test.py --ai`, and
an audit sample from `GET /ai/audit?limit=10`. Paste a sample here before submitting.

## Controls NOT implemented (and why)
| Control | Why not (prototype) | Production approach |
|---|---|---|
| ML-based PII / injection detection (e.g. Azure AI Language PII, Prompt Shields) | regex keeps the stack local and explainable; the brief limits Azure to OpenAI + Blob | add Azure AI Content Safety Prompt Shields + PII detection service |
| Indirect injection scanning of uploaded documents | documents are uploaded only by ADMIN (trusted source) | scan documents at upload; keep document text clearly delimited (already done) |
| Names / addresses masking | hard to do reliably with regex (false positives) | NER-based PII service |
| Distributed rate limit | in-memory per instance is enough for one container | Redis / APIM policies |
| Real human hand-off queue | escalation is flagged and logged only | create a CRM/case-management ticket |
| Output fact-checking by a second model | doubles cost and latency | sample-based offline evaluation + groundedness evaluator |
| Audit store immutability / retention | SQLite volume | append-only storage (Log Analytics / immutable Blob), retention policy |

## Residual risks (viva)
- **Attacks that could still get through:** paraphrased or obfuscated injections ("ign0re prev1ous…", other languages, base64), and multi-turn social engineering.
  The impact is limited because the model has no write tools, tools are ownership-scoped, and grounding with citation validation stops invented content from being returned.
- **PII that could still reach logs:** names, addresses, account numbers in unusual formats, card numbers split across words. Detection: periodic scan of the audit
  table and logs with stricter detectors (`grep -E '[0-9]{12,}'`), alert on hits, and sample review.

## Deployment
- One Dockerfile per service (Python 3.12 slim, non-root user, HEALTHCHECK). `docker-compose.yml` starts 8 services + 4 Postgres + RabbitMQ + Qdrant.
- Startup ordering uses `depends_on: condition: service_healthy` (databases → owners → dependants → gateway). Services also retry DB connections.
- Configuration comes only from environment variables (`.env`). `.env.example` has placeholders, and `scripts/generate_secrets.py` creates local secrets.
- `docker compose up --build -d` from a clean clone, then verify with `python scripts/smoke_test.py`.
