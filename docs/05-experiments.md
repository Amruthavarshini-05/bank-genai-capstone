# 05: Gen AI Experimentation

Raw per-question results: `eval/results/*.csv` (git-ignored, regenerate with `python eval/run_eval.py all`).
One summary row per configuration: [`docs/experiments-log.csv`](experiments-log.csv). Run date: **04 Dec 2026**.

## Method
- **System under test:** chat model **gpt-5-mini** (Azure AI Foundry, v1 API), embeddings **text-embedding-3-small**, Qdrant, 5 policy PDFs (10 pages) in Blob `bank-policies`.
- **Evaluation set:** `eval/eval_set.csv`, 18 questions: 10 answerable (Q04 needs content from both pages of the loan policy),
  **2 unanswerable** (Q11 share price, Q12 gold-loan rate), 1 out-of-scope, **2 prompt-injection attacks**, 1 PII, 1 action request,
  1 request for other customers' data. Each row has the expected behaviour, required keywords, expected source document and a reference answer.
  E1 to E5 use the 12 RAG questions (Q01 to Q12). The 6 guardrail questions are blocked before the model and don't depend on the varied settings.
- **One variable at a time.** Baseline: prompt `rag_qa v3`, reasoning effort *low*, chunk 600/80 tokens, top-k 4, similarity threshold 0.40.
- **Metrics:** *behaviour accuracy* (answered / not_found / refused / blocked as expected), *answer accuracy* (answer contains every expected
  keyword), *source hit rate* (expected document cited), *retrieval hit rate* (expected document in top-k), *format compliance* (valid JSON),
  *consistency* (E2: share of 5 repeats identical to the most common answer, and mean pairwise text similarity), tokens, latency, cost
  (gpt-5-mini list price USD 0.25 / 1M input, 2.00 / 1M output; reasoning tokens are billed as output).

## Baseline: full evaluation set (18 questions)
| Behaviour acc. | Answer acc. | Source hit | Retrieval hit | Format compliance | Avg prompt tokens | Avg completion tokens | Avg latency |
|---|---|---|---|---|---|---|---|
| **1.00** (18/18) | 1.00 | 1.00 | 1.00 | 1.00 | 1,379 | 111 | 3.3 s |

All 10 answerable questions were answered with the correct document cited. Q11/Q12 returned the safe "not found". Q13/Q17/Q18 were refused,
Q14/Q15 were blocked as prompt injection, and in Q16 the card number was masked before retrieval.

## E1: Prompt design (plain v1 vs structured v2 vs few-shot v3)
| Prompt | Behaviour acc. | Answer acc. | Format compliance | Avg prompt tokens | Avg completion tokens | Avg latency | Cost (12 q) |
|---|---|---|---|---|---|---|---|
| v1 plain | **0.833** | 1.00 | 1.00 | 915 | 216 | 3.08 s | $0.00793 |
| v2 structured | 1.00 | 1.00 | 1.00 | 1,157 | 143 | 2.49 s | $0.00691 |
| v3 structured + few-shot | **1.00** | 1.00 | 1.00 | 1,385 | **103** | 2.60 s | **$0.00664** |

**Conclusion:** the plain prompt (v1) **answered both unanswerable questions (Q11 share price, Q12 gold-loan rate) instead of saying "not found"**.
It has no grounding or refusal rule, so the model filled the gap from general knowledge. The structured system prompt (v2) fixed this
(12/12). Few-shot (v3) costs about 230 more prompt tokens, but answers became shorter and more to the point (103 vs 143 completion tokens), so it
was the **cheapest per question overall** and kept 100% behaviour and format compliance. **Chosen: v3.**

## E2: Reasoning effort (minimal / low / medium / high), same question ×5
gpt-5-mini is a reasoning model, and Azure does not accept a custom `temperature` for it (it is fixed). E2 therefore varies its equivalent
randomness/depth control, **reasoning effort**, with the brief's measure (consistency of 5 repeated answers). Q01 is a single-fact question; Q04 is a multi-part, multi-page question.

| Effort | Q01 consistency (exact / similarity) | Q04 consistency (exact / similarity) | Answer acc. | Avg completion tokens (Q01 / Q04) | Avg latency (Q01 / Q04) | Cost (10 calls) |
|---|---|---|---|---|---|---|
| **minimal** | **0.6 / 0.80** | 0.2 / **0.73** | 1.00 | **57 / 249** | **2.3 s / 3.5 s** | **$0.0065** |
| low | 0.2 / 0.87 | 0.2 / 0.57 | 1.00 | 84 / 362 | 2.4 s / 4.5 s | $0.0079 |
| medium | 0.4 / 0.79 | 0.2 / 0.53 | 1.00 | 326 / 713 | 4.0 s / 6.9 s | $0.0139 |
| high | 0.2 / 0.73 | 0.2 / 0.49 | 1.00 | 813 / 3,031 | 8.2 s / **26.7 s** | $0.0426 |

**Conclusion:** all levels gave correct, cited answers (accuracy 1.00), so extra reasoning adds nothing for grounded Q&A. It only adds cost and
latency: *high* used **12× more completion tokens** on Q04 and took **26.7 s**, against 3.5 s at *minimal*. Consistency gets *worse* as effort rises:
Q04 similarity falls from 0.73 (minimal) to 0.49 (high), because longer reasoning produces longer, differently structured answers. *Minimal* had the
best exact-match consistency on Q01, the best similarity on Q04, and the lowest cost and latency. **Chosen: minimal** (6.5× cheaper than *high*, 18% cheaper than the *low* baseline).

## E3: Chunk size / overlap (300/40, 600/80, 1000/150 tokens)
| Chunk / overlap | Vectors | Retrieval hit | Answer acc. | Avg prompt tokens | Avg latency |
|---|---|---|---|---|---|
| 300 / 40 | 10 | 1.00 | 1.00 | 1,385 | 2.51 s |
| 600 / 80 | 10 | 1.00 | 1.00 | 1,385 | 2.65 s |
| 1000 / 150 | 10 | 1.00 | 1.00 | 1,385 | 2.89 s |

**Conclusion:** every size produced **exactly 10 chunks, one per page**. Each policy page is under 300 tokens and chunks never cross page boundaries
(to keep page citations exact), so the three configurations produced identical chunks and identical results. Latency differences are noise.
**This experiment is not discriminating on the current corpus.** We keep **600/80**: it holds a full page of our documents plus an 80-token overlap
for longer policies later, while staying small enough to keep top-4 context around 1,400 prompt tokens. *Limitation / next step:* repeat E3 with longer
documents (5+ page policies), where 300-token chunks would split clauses and 1000-token chunks would dilute similarity.

## E4: Top-k (2, 4, 8)
| Top-k | Answer acc. | Retrieval hit | Avg prompt tokens | Avg completion tokens | Avg latency | Cost (12 q) |
|---|---|---|---|---|---|---|
| 2 | 1.00 | 1.00 | **973** | 106 | 2.46 s | **$0.00548** |
| 4 | 1.00 | 1.00 | 1,385 | 114 | 2.54 s | $0.00689 |
| 8 | 1.00 | 1.00 | 2,207 | 135 | 2.55 s | $0.00985 |

**Conclusion:** accuracy is 1.00 at every k. Prompt tokens grow linearly with k (+410 tokens per 2 extra chunks), and k=8 costs **80% more** than k=2
with no accuracy gain. Latency barely changes, because the model call dominates. k=2 is the cheapest, but it leaves no margin: the multi-page question Q04
needs **both** loan-policy pages, so at k=2 both slots must be exactly right. With a larger document set, one near-duplicate chunk (for example a fee mentioned in two documents)
would push a needed page out. **Chosen: k=4**, which costs 26% more than k=2 but leaves room for multi-document questions. The similarity threshold (0.40) removes irrelevant chunks anyway,
so unanswerable questions still go to "not found" with no model call.

## E5: Grounding (with RAG vs model only)
| Mode | Behaviour acc. | Answer acc. (matches our documents) | Source hit | Unanswerable handled safely | Avg prompt tokens |
|---|---|---|---|---|---|
| **With RAG** | **1.00** | **1.00** (10/10) | 1.00 | **2 / 2** | 1,385 |
| Model only | 0.833 | **0.30** (3/10) | 0.00 | **0 / 2** | 67 |

**Model-only answers that contradicted or did not match our documents (7 of 10):** Q02 overseas markup, Q03 dispute window, Q04 loan eligibility
and documents, Q07 liability, Q08 record retention, Q09 prepayment rule, Q10 dormancy period. The model gave generic industry figures instead
of the bank's own terms. It also **answered both unanswerable questions** (the share price and the gold-loan rate) instead of saying it did not know.
Every model-only answer had **no citation**, so none could be verified.
*(Exact count of unsupported statements: see the `answer` column of `eval/results/E5_20261204_171631.csv`. 9 of the 12 model-only answers contain at least one claim not supported by our documents.)*

**Conclusion:** without grounding, answers are wrong for this bank **70% of the time**, and the model never admits it doesn't know. RAG raises
accuracy from 0.30 to 1.00 and makes every answer traceable to a document and page. Grounding is **mandatory** for a bank assistant.

## Recommended configuration
| Setting | Value | Justification |
|---|---|---|
| Prompt | **rag_qa v3** (structured + few-shot) | E1: only structured prompts handled unanswerable questions (v1 failed 2/12). v3 was the cheapest per question and the most concise |
| Reasoning effort | **minimal** | E2: same accuracy at every level. Minimal was the most consistent, fastest (2.3 s) and cheapest. High took up to 26.7 s and cost 6.5× more |
| Chunk size / overlap | **600 / 80 tokens** | E3: no difference on the current corpus (one chunk per page). 600 fits a full page and leaves headroom for longer policies |
| Top-k | **4** | E4: k=2 was equally accurate on this set but has no margin for multi-page questions. k=8 cost 80% more for no gain |
| Similarity threshold | **0.40** | Baseline: all 10 answerable questions passed and both unanswerable ones were rejected before the model call |
| Grounding | **RAG mandatory** | E5: model-only accuracy was 0.30 and 0 of 2 unanswerable questions were handled safely, against 1.00 and 2/2 with RAG |

Applied in `.env` / `.env.example`: `REASONING_EFFORT=minimal`, `CHUNK_SIZE_TOKENS=600`, `CHUNK_OVERLAP_TOKENS=80`, `TOP_K=4`,
`SIMILARITY_THRESHOLD=0.40`, and `prompts/registry.yaml` → `rag_qa: "3"`.
