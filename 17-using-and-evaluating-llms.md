# Using and Evaluating LLMs

A language model produces likely continuations, but a useful LLM application needs more than fluent text. This chapter introduces inference, prompting, generation controls, evaluation, and practical limitations.

## 1. Inference: Generate One Token at a Time

At inference, a decoder-only language model receives token IDs for a prompt, estimates a probability distribution for the next token, selects one token, appends it to the context, and repeats. Generation stops at a configured limit or a stop token.

A model's **context window** is the maximum amount of input and generated text it can process together, measured in tokens. The prompt, retrieved documents, conversation history, and output all consume this budget. Long contexts may increase cost and do not guarantee that every detail will be used correctly.

## 2. Prompting and Output Controls

A **prompt** is the input that conditions the model. A clear prompt typically states the task, supplies relevant context, defines constraints, and specifies the expected output format. **Few-shot prompting** includes a small number of examples in the prompt; it does not update the model's parameters.

When generating, the model can choose the most likely next token or sample from a distribution:

- **Greedy decoding** always chooses the highest-probability token. It is predictable but can produce repetitive or dull text.
- **Temperature** rescales token scores before sampling. Lower values make choices more concentrated; higher values increase variety. Temperature does not add knowledge or guarantee creativity.
- **Top-k** sampling limits choices to the $k$ highest-scoring tokens.
- **Top-p** sampling keeps the smallest set of likely tokens whose probabilities reach a chosen cumulative probability, then samples from that set.

These controls affect output variation, not factual reliability. Repeat runs can differ when sampling is enabled.

### Calling a Model from an Application

An application usually sends a request to either a hosted model service or a locally running model. The exact client library differs, but the basic boundary is similar:

1. Select the model and provide a structured conversation, commonly with system/developer instructions and a user message.
2. Set generation limits such as maximum output tokens and, if sampling is used, temperature.
3. Send the request using the provider's client or HTTP API.
4. Handle the response, which may contain text, finish status, token usage, and metadata.
5. Validate or constrain the output before another system acts on it.

An API call is not the same as training. The service runs inference with an existing model; changing the prompt does not update its learned parameters.

Keep API credentials in environment variables or a secret manager, not source code or notebooks. Add timeouts and handle rate limits, network errors, unavailable models, malformed responses, and token-limit failures. Retries should be bounded; do not retry an unsafe operation blindly. Track latency and token usage without logging sensitive prompt contents unnecessarily.

Before adding retrieval, make one plain model call with a small, non-sensitive prompt and inspect the response structure. Then measure cost and latency and add clear handling for refusals, empty output, or service failures.

### A simple prompt pattern

```text
Task: Summarize the supplied incident report in three bullet points.
Constraints: Use only details present in the report. Mark unknown details as "not stated".
Report: <insert report text>
Output: Three concise bullet points.
```

The instruction can reduce ambiguity, but the model may still omit or invent details. Verify important claims against the source.

## 3. Retrieval-Augmented Generation

**Retrieval-augmented generation (RAG)** searches a document collection for relevant passages and adds them to the model's prompt. A typical flow is:

1. Split documents into searchable chunks and compute an embedding for each chunk.
2. Store the embeddings in an index.
3. Convert a user question to an embedding and retrieve similar chunks.
4. Include the retrieved passages in the prompt.
5. Generate an answer, ideally with source references.

RAG is useful when information changes or comes from private documents. It improves access to evidence but does not guarantee a grounded answer. Check retrieval quality, document permissions, citation accuracy, and whether the answer is actually supported by the retrieved text.

For a full implementation path, continue with [RAG data and embeddings](18-rag-data-and-embeddings.md), [vector stores and retrieval](19-vector-stores-and-retrieval.md), [building a RAG pipeline](20-building-a-rag-pipeline.md), and [evaluating and operating RAG](21-evaluating-and-operating-rag.md).

## 4. How to Evaluate an LLM Task

There is no single score that measures general intelligence or usefulness. Build a small, representative evaluation set of inputs and expected outcomes before comparing prompts or models. Keep it separate from examples used to tune prompts or fine-tune models.

Choose checks for the task:

- **Exact match or accuracy** for outputs with a clearly correct label or short exact answer.
- **Precision, recall, and F1** for classification and extraction where false positives and missed items have different costs.
- **Task-specific measures** for structured extraction, code tests, or search relevance.
- **Human review with a rubric** for open-ended qualities such as completeness, tone, and support from evidence.
- **Grounding checks** that verify important claims against cited source passages.

Inspect individual failures, not only an aggregate score. Evaluate across relevant input groups, difficult cases, and repeated generations when outputs are stochastic. An LLM judge can help triage results but is itself a model and can share biases or miss errors.

## 5. Reliability, Safety, and Privacy

A **hallucination** is a plausible-looking output that is unsupported or incorrect. Language models can produce them because next-token training rewards plausible continuations, not independent fact verification. Retrieval, constrained outputs, and better prompts can reduce some errors but do not eliminate the need to verify high-impact claims.

Before using an LLM:

- Do not send sensitive information to a service unless its data handling and permissions are appropriate.
- Check whether outputs expose memorized or private information.
- Treat generated code, medical, legal, financial, and safety-critical advice as requiring appropriate review.
- Test prompt injection and untrusted retrieved content when building systems that use tools or documents.
- Keep a human accountable for consequential decisions.

## Review

**Takeaway:** An LLM application combines a model with prompts, context, generation settings, and evaluation. Fluency is not evidence of correctness; verify outputs against the task and its source data.

1. **Question:** Does lowering temperature make a response more factually correct?
   **Answer:** No. It makes sampling more concentrated but does not verify facts.
2. **Question:** What consumes context-window tokens?
   **Answer:** The input prompt, conversation history, retrieved context, and generated output.
3. **Question:** Does RAG guarantee that the model's answer is supported by sources?
   **Answer:** No. Retrieval can fail and the model can misinterpret or ignore retrieved passages.
4. **Question:** Why keep evaluation examples separate from prompt tuning?
   **Answer:** Repeatedly adjusting against the same examples can overfit the prompt and make evaluation optimistic.
