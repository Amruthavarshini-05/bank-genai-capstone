# Bank GenAI Capstone: AI-Enabled Bank Application on Microservices

A retail bank prototype built as **8 microservices** (Python FastAPI) with an **AI Assistant** that uses
**Azure OpenAI** (chat + embeddings) and **Azure Blob Storage** (policy documents). The vector DB is **Qdrant**, and events go through **RabbitMQ**.
Everything runs locally with **one command**: `docker compose up --build -d`.

| Service | Responsibility | Own data store |
|---|---|---|
| api-gateway | Single entry point (port 8080): routing, JWT validation via auth-service, rate limiting, correlation IDs | none |
| auth-service | Register, login, JWT, roles CUSTOMER/ADMIN, seeds the ADMIN user | Postgres `auth-db` |
| customer-service | Customer profile + KYC status | Postgres `customer-db` |
| account-service | Open account, balances, list accounts; atomic + idempotent balance changes | Postgres `account-db` |
| transaction-service | Deposit, withdraw, transfer (idempotent `request_id`), statement; outbox → RabbitMQ | Postgres `transaction-db` |
| notification-service | Consumes `transfer.completed` / `user.login` events, records notifications | SQLite file (volume) |
| document-service | Upload / list / fetch / delete policy docs in Blob container `bank-policies` (ADMIN) | Azure Blob Storage |
| ai-assistant-service | `/ai/chat` (RAG), `/ai/explain-transactions` (function calling), prompts, guardrails, audit | Qdrant + SQLite audit |

See [docs/architecture.md](docs/architecture.md) for diagrams, data ownership and flows.

---

## 1. Prerequisites
- Docker Desktop (or Docker Engine + Compose v2), with about 4 GB RAM free
- Python 3.9+ on your machine (only for the smoke test / eval scripts; they use the standard library only)
- An Azure subscription where you can create Azure OpenAI and Storage resources

## 2. Azure setup (once)
1. **Resource group:** create `rg-bank-genai-capstone` in one region.
2. **Azure AI Foundry / Azure OpenAI resource:** create it, then copy the endpoint and API key from a deployment's sample code
   (for example `https://<resource>.services.ai.azure.com/openai/v1`).
3. **Model deployments** (Azure AI Foundry → Deployments → Deploy base model), with the default content filter **on**:
   - chat: **`gpt-5-mini`** (the project also supports non-reasoning models such as the gpt-4.1 family, which use temperature instead of reasoning effort)
   - embeddings: **`text-embedding-3-small`**
   - Put the exact deployment names in `.env`. `AZURE_OPENAI_API_VERSION=v1` uses the Foundry v1 API, so no dated version is needed.
4. **Storage account:** Standard / LRS. Create container **`bank-policies`** (private). Copy the **Connection string** from **Access keys**.
5. Look up the price per 1M input/output tokens for your chat model and region on the Azure OpenAI pricing page (used for the cost estimate).

## 3. Configure
```bash
cp .env.example .env                # Windows PowerShell: copy .env.example .env
python scripts/generate_secrets.py  # fills JWT_SECRET, INTERNAL_API_KEY, DB/RabbitMQ passwords, ADMIN_PASSWORD
```
Then open `.env` and paste the Azure values: `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, the two deployment names
(defaults `gpt-5-mini` / `text-embedding-3-small`), `AZURE_STORAGE_CONNECTION_STRING`, and check the `PRICE_*` values.
`.env` is git-ignored. **Never commit it.**

## 4. Start everything (one command)
```bash
docker compose up --build -d
docker compose ps                    # all services should become "healthy" (about 1 to 2 minutes the first time)
curl http://localhost:8080/health    # gateway + status of every downstream service
```
Useful UIs: RabbitMQ http://localhost:15672 (user/password from `.env`) · Qdrant dashboard http://localhost:6333/dashboard

## 5. Smoke tests
```bash
python scripts/smoke_test.py         # core banking B1 to B7 (no Azure needed)
python scripts/smoke_test.py --ai    # + uploads sample-docs/ to Blob, ingests, RAG, not-found, guardrails, tool calling, audit
```
AI unit tests (guardrails, retry/back-off, content filter, JSON validation, function-calling flow, with no Azure calls):
```bash
cd services/ai-assistant-service && pip install -r requirements.txt -r requirements-dev.txt && pytest -q
```

## 6. Experiments (E1 to E5)
```bash
python eval/run_eval.py baseline     # or E1 | E2 | E3 | E4 | E5 | all
```
Results go to `eval/results/*.csv`, with one summary row per configuration in `docs/experiments-log.csv`.
Then write up the conclusions in `docs/05-experiments.md`. Tip: temporarily set `AI_RATE_LIMIT_PER_MINUTE=60` while running experiments.

## 7. API
Import `postman/bank-genai.postman_collection.json` (the variables are set automatically by test scripts). Main endpoints:

| Method | Path | Notes |
|---|---|---|
| POST | /auth/register, /auth/login | public |
| POST/GET/PUT | /customers, /customers/me | PATCH /customers/{userId}/kyc (ADMIN) |
| POST/GET | /accounts, /accounts/{id} | 403 for other customers' accounts |
| POST | /transactions/deposit, /withdraw, /transfer | transfer requires `request_id` (idempotency key) |
| GET | /accounts/{id}/statement?from=&to= | newest first, running balance |
| GET | /notifications | own notifications |
| POST/GET/DELETE | /documents, /documents/{name} | ADMIN, Azure Blob |
| POST | /ai/ingest | ADMIN; body optional `{chunk_size, chunk_overlap, collection, force}` |
| POST | /ai/chat | `{question}` → answer, sources, confidence, usage, disclaimer |
| POST | /ai/explain-transactions | `{account_id?, limit}` → tool calls + plain-language answer |
| GET | /ai/audit, /ai/usage/summary, /ai/ingest/stats | ADMIN |
| GET | /ai/config, /health | current AI configuration / liveness |

## 8. Demo
Follow [docs/demo-script.md](docs/demo-script.md), which covers steps 1 to 10 of the brief from a clean start.

## 9. Repository layout
```
docker-compose.yml  .env.example  README.md
services/<8 services>/  (app/, Dockerfile, requirements.txt)   services/_common/common.py (copied into each service)
prompts/            versioned templates + registry.yaml
sample-docs/        5 bank policy PDFs (+ demo-upload/ for the live demo)
eval/               eval_set.csv, run_eval.py
docs/               01..06, architecture.md, demo-script.md, experiments-log.csv
postman/            Postman collection
scripts/            smoke_test.py, generate_secrets.py, make_sample_docs.py, sync_common.py
```

## 10. Troubleshooting
- **Everything is "not_found":** lower `SIMILARITY_THRESHOLD` (text-embedding-3 scores are lower than older models; check `retrieved[].score` in an ADMIN `/ai/chat` response), then restart with `docker compose up -d ai-assistant-service`.
- **`llm_deployment_not_found`:** the deployment names in `.env` must match the Azure deployment names exactly.
- **`unsupported parameter: temperature`:** the chat model is a reasoning model. Set `AZURE_OPENAI_REASONING_MODEL=true`.
- **Empty answers / `llm_output_truncated` in logs:** reasoning used up the token budget. Raise `MAX_OUTPUT_TOKENS` or set `REASONING_EFFORT=minimal`.
- **document-service "degraded":** the Blob connection string is missing or wrong.
- **Reset all data:** `docker compose down -v`.
- After editing `services/_common/common.py`, run `python scripts/sync_common.py`.
