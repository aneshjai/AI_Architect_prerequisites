# Vector Stores and Retrieval

A vector store makes embedded chunks searchable and keeps them connected to their text and metadata. This chapter explains the storage model, search choices, and when a vector database is warranted.

## 1. What a Vector Store Holds

A stored record commonly contains:

| Field | Purpose |
| --- | --- |
| ID | Stable identity for update and deletion |
| Text or payload | The chunk that may be returned to the model |
| Vector | Numeric embedding used for similarity search |
| Metadata | Source, page, tenant, timestamp, permissions, and other filters |

A vector store is more than a list of numbers: a useful system must map search results back to approved source text and metadata. Keep source documents authoritative; an index is a derived representation that can be rebuilt.

## 2. Similarity Search

For a query vector, the store ranks chunk vectors by a similarity or distance measure and returns the top $k$ candidates. **Top-k** is the number of results requested. A small $k$ may omit needed evidence; a large $k$ can add noise and consume the language model's context budget.

- **Exact nearest-neighbor search** compares the query with every vector. It is simple and exact but may be slow for very large collections.
- **Approximate nearest-neighbor (ANN) search** uses an index to find close candidates faster, usually trading a small amount of recall for speed and lower cost. HNSW is a common graph-based ANN index.

For a small corpus, exact search is often enough. Do not add a vector database or ANN tuning before measuring a real retrieval bottleneck.

## 3. Filtering and Access Control

Metadata filters can limit search by document type, date, product, or tenant. Access control is a security requirement, not just a relevance feature: enforce permissions before exposing retrieved text to the prompt or user. A generated answer can reveal restricted content even if the source citation is hidden.

Filter design must match the identity and authorization system. Test attempts to retrieve content from another user or tenant, and apply the same authorization policy to caches, citations, logs, and document previews.

## 4. Retrieval Methods to Combine

### Dense vector search

Finds chunks whose dense embeddings are close to the query. It is good for semantic similarity and paraphrases, but may miss exact codes or names.

### Lexical search

Methods such as BM25 rank documents using query-term matches and term statistics. They work well for rare names, exact phrases, identifiers, and technical terminology, but may miss paraphrases.

### Hybrid search

Combines lexical and dense results. This is often a useful baseline for knowledge systems that contain both natural-language questions and exact identifiers. The two score types are not directly comparable without normalization or a rank-fusion strategy.

### Reranking

A **reranker** takes a smaller set of candidates and scores query-chunk pairs more carefully, often with a cross-encoder model that reads both together. It can improve ordering but adds latency and compute. Retrieve a reasonable candidate set first, then rerank only if evaluation shows a benefit.

## 5. Choosing a Storage Tool

| Tool type | Example | Good fit | Important distinction |
| --- | --- | --- | --- |
| In-memory vector index | Scikit-learn TF-IDF matrix or an in-memory exact index | Learning, tests, and small prototypes | Data disappears when the process ends; usually lexical if using TF-IDF |
| Vector-search library | FAISS | Local or embedded similarity search over vectors | FAISS is an indexing/search library, not by itself a complete document database or access-control system |
| Developer-oriented vector database | Chroma | Local prototyping and simple persistent collections | Still requires deliberate backup, security, and production operations |
| Existing relational database extension | PostgreSQL with pgvector | Teams already operating PostgreSQL and needing vectors alongside relational metadata | Tune indexes and permissions as database operations; not all workloads fit one database |
| Dedicated vector database | Qdrant or Milvus | Larger or distributed vector-search workloads | Adds a service to deploy, secure, monitor, and maintain |
| Managed vector service | Cloud-provider offering | Teams preferring managed infrastructure | Review cost, data residency, access controls, portability, and service limits |

Choose based on corpus size, filtering, update/deletion needs, latency, team operations, and security. A “vector database” does not choose chunking or guarantee good retrieval.

## 6. Keep the Index Reproducible

Record the embedding model and version, chunking settings, source version, metadata schema, and index configuration. If an embedding model changes, vectors may no longer be compatible. Rebuild or version the collection, evaluate the migration, and retain a way to roll back.

Deletion must remove content from derived chunks and vectors as well as the original source, subject to the organization's retention policy. Updating a vector index is part of the data lifecycle.

## Review

**Takeaway:** A vector store provides similarity search plus payload and metadata access. Retrieval quality, authorization, persistence, and index lifecycle remain application responsibilities.

1. **Question:** Does increasing top-k always improve RAG answers?
   **Answer:** No. It may add relevant evidence, but can also add noise, cost, and context pressure.
2. **Question:** Is FAISS a complete production vector database?
   **Answer:** Not by itself. It is a vector indexing and search library; applications still need storage, metadata, permissions, and lifecycle handling.
3. **Question:** Why use hybrid search?
   **Answer:** Dense search can find paraphrases while lexical search can find exact names and identifiers; combining them can cover both.
