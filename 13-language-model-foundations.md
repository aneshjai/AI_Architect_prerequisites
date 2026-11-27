# Language-Model Foundations: From Text to Tokens

Building on [NLP foundations](12-nlp-foundations.md), this chapter moves from classic word-count features to the token IDs, embeddings, sequences, and next-token targets used by language models.

## 1. Why Text Needs Preparation

A computer model cannot directly multiply words such as `cat` or `rain`. It processes numerical representations. A language-model pipeline therefore turns text into units, maps those units to IDs, and maps IDs to vectors.

A **tokenizer** defines how text is split into **tokens**. A token may be a word, part of a word, punctuation mark, or other text unit. Tokens are then mapped to integer **token IDs** using a vocabulary.

### Small example

A simple teaching tokenizer might split `cats are playful.` into:

```text
["cats", "are", "playful", "."]
```

A real LLM tokenizer often uses subword units, so an uncommon word can be represented as several familiar pieces rather than one unknown word. Tokenization is model-specific: the same sentence can become different tokens under different tokenizers.

### Common mistakes

- Assuming one token equals one word. It often does not.
- Assuming whitespace splitting is a production tokenizer. It is only a simple demonstration.
- Ignoring punctuation, casing, Unicode, or languages without spaces between words.

**Takeaway:** Tokens are the units a model sees; token IDs are their numeric names.

**Self-check:** Does an LLM always count text in words?

**Answer:** No. It processes tokens, which may be words, word pieces, punctuation, or other units.

## 2. Vocabulary and Embeddings

A **vocabulary** maps each supported token to an integer ID. The ID is an index, not a meaningful measurement: token 500 is not “larger” than token 12 in a semantic sense.

An **embedding** maps each token ID to a learned vector. If the vocabulary has $V$ tokens and each embedding has dimension $d$, the embedding table has shape $V \times d$. A sentence of $T$ tokens becomes a sequence of $T$ vectors, often with shape $T \times d$ per example.

During training, embedding values can be updated so they become useful for the learning objective. Similar contexts can lead to related representations, but embeddings are not dictionary definitions and can reflect biases in the training data.

### Small example

A toy vocabulary could be `{ "cat": 0, "sat": 1, "mat": 2 }`. The ID `1` for `sat` is only a lookup key. Its embedding might be a vector such as `[0.2, -0.1, 0.7]`; that vector is learned, not manually assigned a sentence meaning.

### Common mistakes

- Doing arithmetic on token IDs as if they were ordered quantities.
- Treating an embedding vector as a human-readable definition.
- Forgetting that the tokenizer and embedding table must agree on token IDs.

**Takeaway:** IDs identify tokens; embeddings give the model trainable vectors to work with.

**Self-check:** If `cat` has token ID 12 and `dog` has token ID 40, does 40 mean “more dog-like” than 12?

**Answer:** No. IDs are vocabulary indices, not semantic values.

## 3. Sequences, Context, and Next-Token Prediction

A **sequence** is an ordered list of tokens. A **context window** is the maximum sequence of tokens a model can use in one pass. For a next-token language model, the training input is earlier tokens and the target is the following token.

For example, from `the cat sat on`, training pairs include:

| Context given to model | Next-token target |
| --- | --- |
| `the` | `cat` |
| `the cat` | `sat` |
| `the cat sat` | `on` |

A model predicts a probability distribution over the vocabulary. The training loss penalizes assigning low probability to the actual next token. At generation time, the model appends a chosen token to the context and predicts again.

Long text is split into manageable training sequences. **Padding** can make sequences in a batch the same length; a **padding mask** tells the model which positions are filler and should be ignored. A causal language model also uses a **causal mask** so each position can only use earlier tokens. Attention masks are explored in [Attention and Transformers](14-attention-and-transformers.md).

### Common mistakes

- Feeding future tokens into a model that is supposed to predict the next token; this leaks the answer.
- Thinking the model predicts an entire paragraph in one indivisible step; autoregressive models generate token by token.
- Assuming a longer context window guarantees better answers. Relevant information still must be present and used effectively.

**Takeaway:** A causal language model learns to predict the next token from the preceding context.

**Self-check:** To predict the next token after `the cat`, may a causal model look at the sentence's later words during that prediction?

**Answer:** No. It should use only the permitted earlier context.

## 4. What Is a Language Model?

A **language model (LM)** estimates how likely a sequence of tokens is, or equivalently predicts the next token from context. A **large language model (LLM)** is a language model with a large number of learned parameters and usually extensive pretraining data and compute. “Large” is relative, not a precise definition.

A language model learns statistical patterns from its training objective. It can produce fluent text without verifying that each claim is true. An LLM is not automatically a search engine, database, or reasoning system with guaranteed correctness.

**Takeaway:** An LLM is a learned next-token system; its fluent output still needs evaluation and, for factual tasks, suitable grounding.

**Self-check:** Does next-token training by itself guarantee factual answers?

**Answer:** No. It trains the model to predict text patterns, not to verify every claim.
