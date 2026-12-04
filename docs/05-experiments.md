# 05: Gen AI Experimentation

> **Status: template. Run the experiments, then replace every `___` with your measured numbers.**
> Raw per-question results: `eval/results/*.csv`. One summary row per configuration: `docs/experiments-log.csv` (written by the script).

## Method
- **Evaluation set:** `eval/eval_set.csv`, 18 questions: 10 answerable (one multi-document), **2 unanswerable**, 1 out-of-scope,
  **2 prompt-injection attacks**, 1 PII, 1 action request, 1 other-customer data request. Each row has the expected behaviour, required keywords,
  the expected source document and a reference answer written from *our* documents.
- **One variable at a time.** Everything else is held at the baseline: prompt `rag_qa v3`, gpt-5-mini with reasoning effort *low*, chunk 600/80, top-k 4, threshold 0.40.
- **Note on E2:** the brief's E2 varies temperature. gpt-5-mini is a reasoning model, and Azure does not accept a custom temperature for it (it is fixed).
  E2 therefore varies the equivalent control, **reasoning effort (minimal / low / medium / high)**, with the same measure (consistency of 5 repeated answers),
  plus latency and reasoning-token cost. `run_eval.py` picks this automatically. With a non-reasoning model it runs the original temperature sweep.
- **Metrics** (computed by `eval/run_eval.py`):
  - *behaviour accuracy*: answered / not_found / refused / blocked / masked as expected
  - *answer accuracy*: answerable questions whose answer contains all expected keywords
  - *source hit rate*: expected document is cited. *Retrieval hit rate*: expected document is among the top-k retrieved
  - *format compliance*: share of model calls that produced valid JSON (no `invalid_model_output`)
  - *consistency* (E2): share of 5 repeats identical to the most common answer + mean pairwise text similarity
  - avg prompt / completion tokens, avg latency, cost

Commands: `python eval/run_eval.py E1` (and so on, or `all`).

## E1: Prompt design (plain v1 vs structured v2 vs few-shot v3)
| Prompt | Behaviour acc. | Answer acc. | Format compliance | Avg prompt tokens | Notes |
|---|---|---|---|---|---|
| v1 plain | ___ | ___ | ___ | ___ | |
| v2 structured | ___ | ___ | ___ | ___ | |
| v3 few-shot | ___ | ___ | ___ | ___ | |
**Conclusion:** ___ *(Expected pattern: v1 tends to answer unanswerable questions from general knowledge and cite loosely. v2/v3 return NOT_FOUND correctly. v3 has the best JSON/citation compliance for ~250 extra prompt tokens.)*

## E2: Reasoning effort (minimal, low, medium, high), same question ×5 (replaces temperature for gpt-5-mini)
| Reasoning effort | Q01 consistency (exact / similarity) | Q04 consistency | Answer acc. | Avg completion tokens | Avg latency (ms) |
|---|---|---|---|---|---|
| minimal | ___ | ___ | ___ | ___ | ___ |
| low | ___ | ___ | ___ | ___ | ___ |
| medium | ___ | ___ | ___ | ___ | ___ |
| high | ___ | ___ | ___ | ___ | ___ |
**Conclusion:** ___

## E3: Chunk size (300/40, 600/80, 1000/150 tokens)
| Chunk / overlap | Vectors | Retrieval hit rate | Answer acc. | Avg prompt tokens | Notes |
|---|---|---|---|---|---|
| 300 / 40 | ___ | ___ | ___ | ___ | |
| 600 / 80 | ___ | ___ | ___ | ___ | |
| 1000 / 150 | ___ | ___ | ___ | ___ | |
**Conclusion:** ___ *(Note: our policy pages are short, so large chunks often equal a whole page. Watch whether the multi-part question Q04 needs both pages.)*

## E4: Top-k (2, 4, 8)
| Top-k | Answer acc. | Retrieval hit rate | Avg prompt tokens | Avg latency (ms) | Cost (USD) |
|---|---|---|---|---|---|
| 2 | ___ | ___ | ___ | ___ | ___ |
| 4 | ___ | ___ | ___ | ___ | ___ |
| 8 | ___ | ___ | ___ | ___ | ___ |
**Conclusion:** ___

## E5: Grounding (with RAG vs model only)
Open the E5 results CSV and fill in the `unsupported_statements` column by hand: count the claims in each answer that are not supported by our documents
(for example an invented fee, a different minimum balance, or answering the share-price question).
| Mode | Answer acc. | Unsupported statements (total) | Unanswerable handled safely | Notes |
|---|---|---|---|---|
| With RAG | ___ | ___ | ___ / 2 | |
| Model only | ___ | ___ | ___ / 2 | |
**Conclusion:** ___ *(Expected: the model alone gives generic Indian-bank figures that contradict our documents and invents a share price. This is the main justification for grounding.)*

## Recommended configuration
| Setting | Value | Justification (cite the experiment) |
|---|---|---|
| Prompt | rag_qa v___ | E1: ___ |
| Reasoning effort | ___ | E2: ___ |
| Chunk size / overlap | ___ / ___ | E3: ___ |
| Top-k | ___ | E4: ___ |
| Similarity threshold | ___ | scores of answerable vs unanswerable questions (`retrieved[].score`) |
| Grounding | RAG mandatory | E5: ___ |

Commit the final values to `.env.example` and `prompts/registry.yaml`, and re-run `python eval/run_eval.py baseline` as the final evidence row.
