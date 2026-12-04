# Architecture Document: Bank GenAI Capstone (D2)

## 1. Context
A retail bank is replacing its monolith with microservices and adding a customer-facing AI Assistant. The assistant answers
product, fee and policy questions from approved documents, explains a customer's own transactions, and does both safely.
Azure is used **only** for Azure OpenAI (chat + embeddings) and Azure Blob Storage. Everything else runs locally in Docker Compose.

## 2. Service diagram
```mermaid
flowchart TB
    C[Client: Postman / scripts] -->|HTTPS :8080| GW[api-gateway<br/>routing · JWT check · rate limit · correlation ID]
    GW -->|validate token| AUTH[auth-service]
    GW --> CUS[customer-service]
    GW --> ACC[account-service]
    GW --> TXN[transaction-service]
    GW --> NOTI[notification-service]
    GW --> DOC[document-service]
    GW --> AI[ai-assistant-service]

    AUTH --- ADB[(auth-db<br/>Postgres)]
    CUS --- CDB[(customer-db<br/>Postgres)]
    ACC --- AcDB[(account-db<br/>Postgres)]
    TXN --- TDB[(transaction-db<br/>Postgres + outbox)]
    NOTI --- NDB[(SQLite file)]
    DOC --- BLOB[(Azure Blob<br/>bank-policies)]
    AI --- QD[(Qdrant<br/>vectors)]
    AI --- AUD[(SQLite<br/>audit log)]
    AI -->|chat + embeddings| AOAI[Azure OpenAI]
    AI -->|read blobs for ingestion| BLOB

    ACC -->|REST: profile exists?| CUS
    TXN -->|REST: ownership + atomic apply| ACC
    AI -->|tool calls with user's JWT| ACC
    AI -->|tool calls with user's JWT| TXN
    TXN -->|transfer.completed| MQ{{RabbitMQ<br/>bank.events}}
    AUTH -->|user.login| MQ
    MQ --> NOTI
```

## 3. Data ownership
| Data | Owner (only writer) | Others get it via |
|---|---|---|
| Users, password hashes, roles | auth-service | JWT claims (`sub`, `role`) |
| Customer profile, KYC status | customer-service | `GET /internal/customers/{userId}` |
| Accounts and **balances** | account-service | `GET /accounts/{id}` (owner check), internal endpoints |
| Transaction requests, ledger (statement), outbox | transaction-service | `GET /accounts/{id}/statement` |
| Notifications | notification-service | `GET /notifications` |
| Policy documents | document-service (Blob container) | AI service reads blobs read-only for ingestion |
| Chunks + vectors, audit log, ingest state | ai-assistant-service | `/ai/*` endpoints |

There is **no shared database**: each service has its own container/volume and its own credentials. Cross-service IDs
(for example `customer_id` = auth user id) are plain values with no foreign keys across services.
`/internal/*` endpoints need an `X-Internal-Key` header and are **blocked at the gateway**.

## 4. Inter-service rules (implemented)
- Synchronous calls use REST with timeouts (`HTTP_TIMEOUT_SECONDS`, default 5 s). Timeouts map to **504** and an unreachable service maps to **502**, both as structured JSON.
- Every service exposes `GET /health`. Every error body is `{"error": {status, code, message, details, correlation_id, service}}`.
- The gateway creates or forwards `X-Correlation-ID`. Every service logs it in JSON logs and forwards it on REST calls and in events.
  To trace one request: `docker compose logs | grep <correlation-id>`.

## 5. Money movement and idempotency
```mermaid
sequenceDiagram
    participant C as Client
    participant T as transaction-service
    participant A as account-service
    participant Q as RabbitMQ
    participant N as notification-service
    C->>T: POST /transactions/transfer {request_id, from, to, amount}
    T->>T: request_id already completed? -> return stored result (idempotent_replay=true)
    T->>A: GET /accounts/{from} (caller's JWT) -> 403 if not owner
    T->>A: POST /internal/accounts/apply {op_id="txn:"+request_id, [-amt from, +amt to]}
    A->>A: one DB transaction: lock rows, check funds, update both balances, insert op_id (PK)
    A-->>T: balances after (or stored result if op_id seen before)
    T->>T: one DB transaction: request + 2 ledger rows + outbox event
    T-->>C: 201 Created (does not wait for notifications)
    T->>Q: background: publish outbox event (retried every 5 s until published)
    Q->>N: transfer.completed (durable queue)
    N->>N: insert notification per recipient (dedupe key = event_id:user)
```
- **Atomic:** both balances change in one Postgres transaction inside account-service (the only owner of balances).
- **No double debit:** idempotency is checked twice, by `request_id` in transaction-service and by `op_id` (primary key) in account-service.
  If transaction-service crashes after the debit, a client retry with the same `request_id` gets the stored balances back and does not apply the debit again.
- **Notification-service down:** the transfer still succeeds. The event waits in the outbox or the durable RabbitMQ queue and is processed later. Duplicate deliveries are ignored.

## 6. AI flows
### 6.1 RAG Q&A: `POST /ai/chat`
```mermaid
flowchart LR
    Q[question] --> RL[per-user rate limit] --> G1[input guardrails<br/>size · PII mask · injection · scope · human]
    G1 -- blocked/refused/escalated --> R1[safe response + audit]
    G1 -- pass --> E[embed masked question<br/>Azure OpenAI embeddings]
    E --> S[Qdrant top-k]
    S --> TH{score ≥ threshold?}
    TH -- no --> NF[NOT FOUND - model not called]
    TH -- yes --> P[prompt template rag_qa vN<br/>+ chunks as context]
    P --> LLM[Azure OpenAI chat<br/>JSON mode · retry/back-off]
    LLM --> V[validate JSON schema<br/>1 repair attempt]
    V --> GR{sources ⊂ retrieved?}
    GR -- no --> NF
    GR -- yes --> G2[output guardrails<br/>PII mask · leak canary] --> CF{confidence < 0.5?}
    CF -- yes --> ESC[answer + escalation flag]
    CF -- no --> ANS[answer + citations + usage + disclaimer]
```
### 6.2 Ingestion: `POST /ai/ingest` (ADMIN)
Blob `bank-policies` → download → extract text per page (PDF/DOCX/TXT) → token chunks with overlap (never across pages) →
embeddings in batches of 64 → Qdrant upsert with metadata `{document, blob_path, page, chunk_id, upload_date, etag, chunk_size}`.
Re-ingestion compares each blob's **ETag** and the chunk settings with the stored ingest state: unchanged blobs are skipped, changed blobs
have their old chunks deleted and new ones added, and deleted blobs have their chunks removed. Point IDs are `uuid5(collection/chunk_id)`, so a re-run can never duplicate chunks.

### 6.3 Transaction explanation: `POST /ai/explain-transactions` (function calling)
The model gets two tools: `get_recent_transactions(account_id, limit)` and `list_my_accounts()`. When the model asks for a tool,
the AI service runs it **with the caller's own JWT**, so account-service answers 403 for anyone else's account (returned to the model as `ACCESS_DENIED`).
Data is minimised and masked (account number → `XXXXXX1234`) before the model sees it. The loop runs at most 4 rounds, and the tool trace is returned and audited.

## 7. Security summary
JWT (HS256) issued by auth-service, validated by the gateway (through auth-service, with a 30 s cache) and again inside each service.
Passwords are hashed with bcrypt. All secrets come from `.env` (git-ignored). Containers run as non-root. Internal endpoints are protected by a shared key and blocked at the gateway.
Rate limits: 120 requests/min per user at the gateway, and `AI_RATE_LIMIT_PER_MINUTE` (10) per user on the AI endpoints.

## 8. Moving to a managed environment (viva)
- **Compute:** Azure Container Apps or AKS, one app per service, with the gateway replaced or fronted by Azure API Management.
- **Data:** Azure Database for PostgreSQL (one database per service), Azure Service Bus instead of RabbitMQ, Azure AI Search or managed Qdrant.
- **Secrets:** Azure Key Vault plus managed identity (no keys in env files), with Entra ID for Azure OpenAI and Blob access.
- **Scaling:** stateless services scale horizontally. The in-memory rate limiter moves to Redis or APIM policies.
- **Monitoring:** Application Insights / OpenTelemetry with correlation IDs as trace IDs, and alerts on 5xx, latency, token spend and guardrail-block spikes.
