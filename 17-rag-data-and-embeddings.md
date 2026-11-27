# RAG Foundations: Documents, Chunks, and Embeddings

Retrieval-augmented generation (RAG) gives a language model relevant external information at answer time. Before discussing vector databases, understand what is prepared and indexed.

## 1. Why RAG?

A pretrained model's parameters are not a reliable, searchable copy of every current or private document. It can also answer without evidence. RAG retrieves relevant passages from an approved knowledge source and supplies them as context to the model.

Use RAG when the answer should rely on changing, private, or source-cited information. It is not automatically needed for general writing or a task that does not require external facts.

## 2. Two Stages: Indexing and Querying

**Indexing** prepares knowledge before a user asks a question:

1. Connect to approved sources such as PDFs, HTML pages, internal guides, or database records.
2. Extract text and useful structure; remove obvious navigation noise and duplicates.
3. Split content into chunks and attach metadata.
4. Convert chunks to embeddings and store them in a searchable index.

**Querying** happens per request:

1. Accept a question and identify the user's permissions and filters.
2. Convert the question into a representation compatible with the indexed content.
3. Retrieve likely relevant chunks.
4. Put selected chunks into the model context and ask it to answer from that evidence.
5. Return the answer and useful source references, or say the available evidence is insufficient.

Updating the source documents normally means reprocessing affected chunks and index entries; it does not necessarily mean retraining the LLM.

## 3. Parsing and Chunking

A **chunk** is a piece of a source document indexed and retrieved as one unit. Chunking is needed because documents may be longer than the model's context window and users usually need a relevant passage rather than an entire file.

Common strategies:

- **Fixed-size chunks:** split after a chosen number of tokens or characters. Simple, but can split a table, heading, or sentence in the wrong place.
- **Structure-aware chunks:** split by headings, paragraphs, pages, or records. This preserves meaning better when source structure is reliable.
- **Overlapping chunks:** repeat a small amount of text across neighboring chunks so a boundary does not remove context. Too much overlap increases duplicate results and index size.

There is no universally correct chunk size. Small chunks are specific and easier to fit into prompts, but may lose context. Large chunks preserve context, but can dilute retrieval relevance, consume more tokens, and include distracting text. Start with a structure-aware baseline and evaluate with real questions.

### Metadata and source tracking

Store useful metadata with every chunk: stable document ID, title, source URI, page or section, update time, access group, and chunk number. Metadata supports filtering, source citations, updates, deletion, and debugging.

Preserve provenance: each chunk should be traceable to its source. Do not lose page or section information if users need to verify answers.

## 4. Embeddings

An **embedding model** maps text to a vector of numbers. Texts with related meaning are intended to have vectors that are near each other under a chosen similarity measure. A chunk embedding is stored at indexing time; the query is embedded at search time.

The query and document embeddings must be compatible: use the same embedding model and the model's intended query/document encoding procedure. Changing embedding models or preprocessing generally requires re-embedding the collection; vectors from unrelated embedding spaces cannot be compared meaningfully.

### Sparse and dense representations

- **Sparse lexical vectors**, such as TF-IDF, mostly record which terms matter. They are fast and can work well for exact names, rare identifiers, and keyword-heavy documents.
- **Dense semantic embeddings** are shorter, dense vectors learned to represent meaning. They can retrieve paraphrases that share few exact words, but can still miss a rare product code or confuse similar concepts.

Dense does not mean “understands the document.” Both approaches are representations optimized for particular patterns, and retrieval must be tested on the domain.

## 5. A Retrieval Score

A vector search compares a query vector $q$ with a chunk vector $d$. **Cosine similarity** is one common score:

$$
\operatorname{cosine}(q,d) = \frac{q \cdot d}{\|q\|\,\|d\|}
$$

It compares direction while normalizing vector magnitudes. Other systems use dot product or Euclidean distance. Higher or lower scores mean “closer” depending on the selected metric and API. Similarity is a ranking signal, not a probability that the chunk answers the question.

## 6. Common Mistakes

- Treating chunk size as a universal constant instead of an evaluated setting.
- Embedding a query with a different model than the indexed documents.
- Discarding source, page, or permission metadata during parsing.
- Assuming a high similarity score proves the passage is correct or sufficient.
- Ignoring tables, code blocks, scanned PDFs, and other content that text extraction may damage.
- Re-indexing with a new embedding model without rebuilding existing vectors.

## Review

**Takeaway:** RAG quality begins with approved sources, sound parsing, useful chunk boundaries, compatible embeddings, and traceable metadata.

1. **Question:** What is the main trade-off between small and large chunks?
   **Answer:** Small chunks are precise but may lose context; large chunks retain context but can dilute relevance and use more prompt tokens.
2. **Question:** Can vectors from different embedding models usually be compared directly?
   **Answer:** No. They generally represent different spaces; re-embed the collection when changing models.
3. **Question:** Does cosine similarity give the probability that a passage is correct?
   **Answer:** No. It is a similarity score used for ranking.
