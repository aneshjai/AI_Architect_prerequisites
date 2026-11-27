# Attention and Transformers

Transformers are the neural-network architecture behind many modern language models. This chapter explains the key attention calculation and the pieces around it without assuming advanced linear algebra.

## 1. Why Attention Helps

A sentence can contain words whose meaning depends on other words. In `The animal did not cross the road because it was tired`, interpreting `it` requires looking at context. Attention lets a model weigh information from different token positions when building a representation for the current position.

Older sequence models often processed tokens one by one while carrying a state forward. A transformer can calculate attention across positions in parallel during training, while a causal language model still prevents each position from seeing future tokens.

## 2. Query, Key, and Value

For each input token vector, learned linear layers create three vectors:

- **Query (Q):** what information this position is looking for.
- **Key (K):** what information this position offers for matching.
- **Value (V):** the information passed along if the position is attended to.

The analogy is a search: compare a query with keys, then use the resulting weights to combine values. These are learned numerical operations, not literal questions or labeled facts.

For a sequence, **scaled dot-product attention** is:

$$
\operatorname{Attention}(Q,K,V) = \operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}} + M\right)V
$$

Here $QK^T$ measures query-key compatibility, $d_k$ is the key-vector size, and $M$ is an optional mask. Dividing by $\sqrt{d_k}$ keeps scores at a useful scale; softmax turns each row into weights that sum to one. The output is a weighted mixture of value vectors.

### Small example

If a word's query gives high attention weight to a preceding noun, its updated representation can use more information from that noun. The model learns these weights from training; a programmer does not hand-code a rule such as “pronouns refer to the nearest noun.”

## 3. Causal Masks and Position

For next-token prediction, a position must not attend to later tokens. A **causal mask** sets future-position scores to negative infinity before softmax, making their attention weights zero. Without this mask, training could reveal the answer token to the model.

Attention by itself does not know token order. Transformers add **positional information**, commonly through learned position embeddings or positional encodings, so the model can distinguish `dog bites person` from `person bites dog`.

**Takeaway:** Attention mixes information across positions; causal masks and positional information make it suitable for ordered next-token prediction.

**Self-check:** Why mask future tokens during causal language-model training?

**Answer:** To ensure each prediction uses only the allowed preceding context, not the target or later tokens.

## 4. Multi-Head Attention and a Transformer Block

**Multi-head attention** runs several attention operations with different learned projections. Each head can represent different relationships; their outputs are combined and projected. It does not guarantee that each head has a clean human-interpretable role.

A common transformer block includes:

1. Multi-head attention.
2. A **residual connection**, which adds a block's input to its output and helps information and gradients flow.
3. **Layer normalization**, which normalizes activations in a layer to support stable optimization.
4. A position-wise **feed-forward network**, usually two linear transformations with a nonlinear activation between them.
5. Another residual connection and normalization, depending on the architecture's exact ordering.

Many blocks are stacked. The resulting model transforms token embeddings into contextual representations: the representation at a position depends on the surrounding permitted context.

## 5. Encoder, Decoder, and Decoder-Only Models

- **Encoder-style transformers** can attend to context on both sides of a token. They are useful for understanding or representing an entire input, such as classification or retrieval embeddings. BERT is a familiar example.
- **Decoder-style transformers** use causal attention and are suited to generating text token by token. GPT-style models are familiar examples.
- **Encoder-decoder transformers** use an encoder for an input and a decoder to generate an output conditioned on it. They are common for sequence-to-sequence tasks such as translation.

An architecture name does not determine the full product behavior. Training objectives, data, fine-tuning, tools, and safeguards matter too.

## 6. When to Use These Ideas

For a beginner, treat transformers as the standard architecture to understand for modern LLMs. For small text classification tasks, a simpler linear model may be enough. For long-context language generation or broad language tasks, a pretrained decoder-style transformer is a common starting point, subject to compute, data-governance, and evaluation constraints.

A transformer is not automatically an LLM: the architecture can be small or used for images, audio, or other data. LLM usually refers to scale and language-model training, not to a unique layer type.

## 7. Companion Example

The [token-and-attention example](examples/04_tokens_and_attention.py) uses a tiny whitespace vocabulary and random PyTorch weights to show token IDs, tensor shapes, and a causal attention mask. It is a mechanics demonstration, not a trained language model and not intended to generate useful text.

After this chapter, continue to the [tiny language-model lab](16-tiny-language-model-lab.md) to train a small next-character predictor with a causal transformer block.

## Review

**Takeaway:** A transformer repeatedly uses attention and feed-forward blocks to build contextual representations. Causal decoder-only transformers are a common foundation for generative LLMs.

1. **Question:** What do attention weights combine?
   **Answer:** Value vectors, using weights computed from query-key compatibility.
2. **Question:** Why add positional information?
   **Answer:** Attention alone does not encode the order of tokens.
3. **Question:** Is every transformer an LLM?
   **Answer:** No. Transformers can be small, non-language models, or encoder systems that do not generate text.
