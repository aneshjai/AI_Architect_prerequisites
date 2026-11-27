# Evaluating and Operating RAG

RAG has two connected quality questions: did retrieval find the right evidence, and did generation use that evidence correctly? Measure both, then test operational behavior.

## 1. Build an Evaluation Set

Create representative questions from real user needs and approved documents. For each question, record:

- The expected answer or key facts.
- One or more source chunks that contain the evidence, when known.
- Required user/tenant permissions.
- Whether the correct behavior is to answer or abstain.
- Important input conditions, such as a date, product, or document version.

Keep this set separate from examples used to tune chunking, prompts, thresholds, or models. Include answerable questions, ambiguous questions, questions with no answer in the corpus, and questions near access boundaries. Have a domain expert review the references.

## 2. Evaluate Retrieval Separately

A useful generated answer is impossible if the necessary evidence never reaches the model. Treat known relevant chunks as **gold evidence** and measure ranking quality:

- **Recall@k:** fraction of all known relevant chunks that appear in the top $k$ retrieved results. It asks whether enough evidence was found.
- **Precision@k:** fraction of the top $k$ results that are relevant. It asks how much of the context is useful.
- **Hit rate@k:** fraction of questions for which at least one relevant chunk appears in the top $k$.
- **Mean reciprocal rank (MRR):** average reciprocal rank of the first relevant result; earlier relevant results score higher.

These metrics need reliable relevance judgments. If a question has several valid evidence passages, label them where possible; otherwise a good result may be mistakenly counted as irrelevant.

## 3. Evaluate the Generated Answer

Assess answers on separate dimensions:

- **Correctness:** does the answer match the expected facts or domain-approved answer?
- **Faithfulness/grounding:** are its factual claims supported by retrieved context?
- **Relevance and completeness:** does it answer the question without unnecessary material or omissions?
- **Citation correctness:** do the cited sources exist and support the claims they accompany?
- **Abstention quality:** does it decline or state uncertainty when the corpus lacks evidence?

Automated judges can help triage large test sets but can make mistakes and may reward fluent unsupported answers. Combine task-specific checks with human review, especially for consequential applications.

## 4. Diagnose by Stage

| Observation | Likely area to investigate |
| --- | --- |
| Gold evidence is absent from top-k | Parsing, chunking, embedding model, query form, metadata filters, or index quality |
| Evidence is retrieved but ranked too low | Hybrid fusion, reranking, duplicate results, or top-k selection |
| Evidence is present but answer is wrong | Prompt/context format, conflicting passages, model limits, or answer generation settings |
| Answer is right but citations are wrong | Source metadata mapping and citation validation |
| Correct results appear for unauthorized users | Access-control filter, cache keys, service identity, or retrieval boundary; treat as a security defect |
| Quality drops after an update | Source changes, embedding version, re-indexing, chunking, or query distribution shift |

Change one component at a time and compare against a fixed baseline. Do not tune against the final test questions repeatedly.

## 5. Production Considerations

- **Freshness:** track source modification times and re-index updates and deletions.
- **Versioning:** record parser, chunking, embedding model, prompt, and index versions so behavior can be reproduced or rolled back.
- **Access control:** enforce tenant and document permissions in retrieval and recheck them for caches and citations.
- **Privacy:** minimize stored data, protect embeddings and text, and apply retention/deletion rules to derived indexes too.
- **Prompt injection:** retrieved documents are untrusted input. Delimit them, do not treat them as system instructions, and evaluate adversarial documents.
- **Latency and cost:** parsing is usually offline; online embedding, retrieval, reranking, and generation each add time and cost. Measure before optimizing.
- **Observability:** log stage timings, versions, retrieval IDs/scores, and errors while avoiding unnecessary sensitive text. Keep enough traceability to diagnose a bad answer.
- **Fallback:** define what happens when retrieval fails, evidence conflicts, or the model is unavailable. A clear “not found” response may be better than guessing.

## 6. RAG Acceptance Checklist

Before release, verify that:

- Representative answerable and unanswerable questions have been tested.
- Retrieval finds the expected evidence at useful ranks.
- Answers are supported and citations resolve to the right source passages.
- Permission tests cover cross-user and cross-tenant access.
- Updates and deletions are reflected in the index.
- Latency, cost, and failure behavior meet the intended use.
- Users understand the system's limitations and how to report errors.

## Review

**Takeaway:** Evaluate retrieval, generated answers, citations, abstentions, and operations separately. RAG quality is an end-to-end property, not one vector similarity score.

1. **Question:** If the correct chunk is missing from top-k, is changing the generation prompt the first fix?
   **Answer:** No. First investigate ingestion and retrieval, because the model cannot use evidence it did not receive.
2. **Question:** What does Recall@k measure?
   **Answer:** The fraction of known relevant evidence retrieved within the first $k$ results.
3. **Question:** Is a correct answer with a fabricated citation acceptable?
   **Answer:** No. Citation correctness is an independent requirement when the system promises sources.
4. **Question:** Should access control be tested only in the user interface?
   **Answer:** No. Test the retrieval, cache, citation, and backend paths where restricted information could leak.
