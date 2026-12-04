# 01: Generative AI Use Cases (Introduction to GenAI)

**Bank:** Kaveri Retail Bank (fictional) · **Capability:** customer-facing AI Assistant (`ai-assistant-service`)

## Candidate use cases
| # | Use case | Value | Data needed | Risk if wrong |
|---|---|---|---|---|
| 1 | **Policy & product Q&A (RAG)** ✅ implemented | 24x7 answers on fees, limits and policies; fewer branch and call-centre queries; consistent answers | Approved policy documents in Azure Blob (terms, fee schedule, loan policy, dispute procedure, privacy policy) | Wrong fee or deadline quoted → customer loss, complaints, mis-selling. Mitigated by grounding, citations, not-found and disclaimer |
| 2 | **Explain my transactions** ✅ implemented | Plain-language view of recent activity, for less financially literate customers | The logged-in customer's own ledger (through tool calling, ownership checked) | Mis-describing a debit or showing another customer's data (privacy breach). Mitigated by tool scoping and data from the tool only |
| 3 | Complaint / dispute triage | Classify and route complaints, draft acknowledgements, meet regulatory timelines | Complaint text, dispute procedure, case history | Wrong routing delays resolution and breaches turnaround time; needs human review |
| 4 | Relationship-manager assistant (internal) | Summarise customer profile and product holdings before a meeting | CRM, accounts, KYC | Leakage of customer data to the wrong staff member; hallucinated holdings |
| 5 | KYC document extraction | Faster onboarding by extracting fields from ID documents | Scanned IDs (heavy PII) | Wrong identity data feeds into AML failures; very high privacy risk |

## Selected for this prototype
**(a) Policy and product Q&A via RAG** and **(b) plain-language explanation of the logged-in customer's recent transactions.**
They give clear customer value, use data we already control (approved documents and the customer's own ledger), and their risks can be
controlled with grounding, citations, ownership-scoped tools and guardrails. Use cases 3 to 5 need human-in-the-loop workflows and more PII handling,
so they are out of scope for this prototype.

## What generative AI must NOT do in this bank
- **Execute or approve anything:** no transfers, payments, loan approvals, limit changes or account closures. The assistant refuses and points to the proper channel.
- **Give financial or investment advice:** no stock tips or product recommendations based on personal circumstances. Every response carries a disclaimer.
- **Make credit, KYC or fraud decisions:** these stay with rule-based systems and humans.
- **Reveal another customer's data** or its own system instructions.
- **Answer from general knowledge** when the bank's documents are silent. It says "not found" instead.
