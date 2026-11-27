# NLP Foundations: From Text to Useful Features

Natural language processing (NLP) is the field of building systems that work with human language. This chapter is a bridge from general machine learning to language models: it shows how text can be represented for classic ML before learning how LLMs tokenize and model sequences.

## 1. Common NLP Tasks

NLP is not one model or one learning method. It includes tasks such as:

- **Text classification:** assign a category, such as route a support request to billing or technical support.
- **Information extraction:** identify items such as dates, names, product IDs, or key fields.
- **Search and retrieval:** rank passages that may answer a query.
- **Machine translation and summarization:** transform or shorten text.
- **Language modeling:** estimate or generate likely token sequences; this leads directly to LLMs.

A text task can use supervised learning, self-supervised learning, or retrieval, depending on its goal and available feedback.

## 2. Prepare Text Carefully

A text pipeline may normalize casing, handle punctuation, remove unwanted markup, and split text into tokens. The choices depend on the task. For example, lowercasing may help general topic classification but can destroy a meaningful distinction in a case-sensitive product code. Stop-word removal can reduce noise for some search tasks, but words such as “not” can reverse meaning.

Text cleaning should preserve information needed to answer the task. Fit any vocabulary or statistical transformation on training data only, then reuse it for validation, test, and future examples to avoid leakage.

## 3. Classical Text Representations

### Bag of words

A **bag-of-words** representation records which words occur and often how often, without preserving their order. A vocabulary defines columns; each document becomes a sparse numeric vector. A sparse vector has many zero values because a document uses only a small fraction of the full vocabulary.

For example, with vocabulary `["late", "package", "refund"]`, the text “late package package” becomes `[1, 2, 0]` if raw word counts are used.

### N-grams

An **n-gram** is a sequence of $n$ neighboring tokens. Unigrams are individual tokens; bigrams are two-token sequences. Bigrams can preserve a little word order: `not helpful` differs from `helpful`. Larger n-grams create more features and become increasingly rare.

### TF-IDF

**Term frequency-inverse document frequency (TF-IDF)** weights a word by how often it occurs in a document and how uncommon it is across the collection. A word frequent in one document but rare overall can receive a higher weight than a word appearing in every document. Exact formulas vary by implementation. TF-IDF is a strong, fast baseline for many small text classification and lexical-search tasks.

These representations are called **sparse lexical features**. They work well for words and phrases present in the input, but they do not naturally understand synonyms: “car” and “automobile” are separate features unless the data or model connects them.

## 4. A First NLP Model

For labeled text categories, a practical baseline is:

1. Split examples into training and test data, stratifying when useful.
2. Convert text to TF-IDF word and phrase features.
3. Train logistic regression or a linear support vector machine.
4. Evaluate using a confusion matrix and class-specific precision, recall, and F1.
5. Inspect errors and compare against a simple majority-class baseline.

The [text-classification example](examples/02_text_classification.py) implements this with synthetic support messages. It uses a pipeline so TF-IDF vocabulary and weights are fitted on training data only.

## 5. From Text Features to Language Models

Classical TF-IDF features usually represent a document as one vector; token order is mostly discarded except for explicitly added n-grams. A language model instead processes an ordered sequence of token IDs and predicts tokens from context. LLM tokenizers can use subwords rather than whole words, and neural embeddings turn token IDs into learned dense vectors.

Earlier neural sequence models, such as recurrent neural networks (RNNs), processed tokens in order while carrying a hidden state. Long-range information could be difficult to retain. Transformers use attention to relate positions more directly and process training positions in parallel, with causal masking for next-token generation. You do not need to study RNN implementations to start with LLMs; this contrast explains why transformers became important.

Continue with [Language-Model Foundations](13-language-model-foundations.md) for subword tokenization, token IDs, embeddings, context windows, and next-token targets.

## 6. Common Mistakes and Limits

- Treating TF-IDF similarity as semantic understanding. It primarily reflects lexical overlap and weighting.
- Removing punctuation, casing, numbers, or stop words without checking whether they contain signal.
- Fitting the vocabulary on all data before a split. The test set must not influence feature construction.
- Using only accuracy for imbalanced categories. Check per-class errors and F1 as appropriate.
- Assuming classic text baselines are obsolete. They are fast, interpretable comparisons and can be sufficient for narrow tasks.
- Assuming a transformer is always better. It brings more compute, data, and evaluation needs; compare it to a baseline.

## Checkpoint

Before moving to LLM tokenization, be able to explain:

1. How a labeled message becomes TF-IDF features and a predicted class.
2. Why bag-of-words loses most word order and what n-grams add.
3. Why TF-IDF is not the same as a dense semantic embedding.
4. Why next-token language modeling needs an ordered context.

**Takeaway:** Classical NLP turns text into measurable features for tasks such as classification and search. LLMs build on text processing but learn contextual representations and next-token patterns over token sequences.
