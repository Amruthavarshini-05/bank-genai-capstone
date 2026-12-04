# 04: RAG & Vector Database

## Stores
- **Document store:** Azure Blob Storage, container `bank-policies` (only place documents are read from).
- **Vector DB:** Qdrant (local container), collection `bank_policies` (cosine distance, dimension taken from the embedding model, 1536 for text-embedding-3-small).
  Experiment collections are `bank_policies_c300`, `bank_policies_c600` and `bank_policies_c1000`.

## Documents (sample-docs/)
| Document | Pages | Topics |
|---|---|---|
| savings-account-terms.pdf | 2 | eligibility, minimum balance, non-maintenance charge, interest, dormancy, closure |
| fees-and-charges-schedule.pdf | 2 | card fees, overseas markup, ATM, NEFT/RTGS/IMPS/UPI, cheques, other services |
| loan-eligibility-policy.pdf | 2 | eligibility, credit score, amounts, documents, fees, prepayment |
| card-dispute-procedure.pdf | 2 | how and when to dispute, liability, timelines, chargeback |
| privacy-policy.pdf | 2 | data collected, use, sharing, retention, AI assistant, grievances |
| demo-upload/fixed-deposit-premature-withdrawal-policy.pdf | 2 | **uploaded live in the demo** (FD penalty, partial withdrawal, loan against FD) |

These are fictional. Edit `scripts/make_sample_docs.py` to make your own set (the brief forbids sharing a document set between teams).

## Ingestion pipeline (`app/rag.py` → `Ingestor.run`)
1. **Upload:** `POST /documents` (document-service, ADMIN) → Blob `bank-policies/<name>` with metadata `uploaded_by` and `uploaded_at`.
2. **Read + extract:** list blobs, download, extract text **per page** (pypdf / python-docx / txt; form-feed or `=== Page N ===` markers split txt/docx pages).
3. **Chunk:** sliding token window, `CHUNK_SIZE_TOKENS` with `CHUNK_OVERLAP_TOKENS` overlap, never across pages (so page citations stay exact).
   Metadata: `document, blob_path, page, chunk_id (<doc>::p<page>::c<n>), chunk_index, tokens, upload_date, etag, chunk_size, chunk_overlap`.
4. **Embed + store:** Azure OpenAI embedding deployment, in batches of 64 → Qdrant upsert.
5. **Re-ingestion without duplicates:** the ingest state (ETag + chunk settings per blob per collection) is stored in the audit DB.
   Unchanged blobs are skipped, changed blobs have their old chunks deleted first, deleted blobs are removed, and point IDs are deterministic `uuid5`.
   Evidence: run `POST /ai/ingest` twice. The second run shows `skipped_unchanged` and the same `vector_count`.

## Query pipeline (`/ai/chat`)
5. Embed the (PII-masked) question → Qdrant `query_points` top-k (`TOP_K`).
6. Keep chunks with `score ≥ SIMILARITY_THRESHOLD` and build the prompt from `rag_qa` with `[Source i: <doc> | page <n>]` headers.
7. Chat model → validated JSON → **citations** (document + page + chunk id + score) in the response.
8. **No chunk above the threshold means `status: not_found`**, with the message "I could not find this in the bank's documents…", **and no chat call**.
   The same response is returned if the model answers `NOT_FOUND` or cites nothing that was retrieved.

### Threshold note
The brief's template suggests 0.75. With `text-embedding-3-*`, cosine scores for clearly relevant chunks are typically around 0.35 to 0.65, so 0.75 would make
almost every question "not found". The default here is **0.40**. Confirm or adjust it with the eval set: an ADMIN `/ai/chat` response includes
`retrieved[].score` for every top-k chunk. Pick the value that keeps all answerable questions above it and the unanswerable ones below it.

## Evidence checklist (D6)
- [ ] Screenshot: Azure portal → container `bank-policies` with 5+ blobs
- [ ] `docker compose logs ai-assistant-service | grep document_ingested` (ingestion logs)
- [ ] Qdrant dashboard (http://localhost:6333/dashboard) or `GET /ai/ingest/stats`, showing collection and chunk count
- [ ] `python eval/run_eval.py baseline` → 10 answerable questions with citations + 2 "not found" (in `eval/results/`)
