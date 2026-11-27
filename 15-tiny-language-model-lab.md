# Lab: Train a Tiny Language Model

This lab joins the previous ideas into one small implementation: text becomes token IDs, a neural network reads token context, training minimizes next-token loss, and generation repeatedly predicts the next token.

> This is a toy character-level language model, not an LLM. Its purpose is to make the training mechanics visible on a CPU-sized example.

## Before You Begin

Know the basics of Python, tensors, embeddings, neural-network layers, cross-entropy loss, backpropagation, and optimizer steps. The core PyTorch lessons on tensors and the training loop in the [PyTorch course](../AI_Architect-1_coreAI/README.md) are a useful hands-on checkpoint.

Install PyTorch for your system using the [official selector](https://pytorch.org/get-started/locally/). From this folder, run:

```bash
python3 examples/06_tiny_language_model.py
```

The script uses a tiny built-in corpus and downloads no model or dataset.

## The Training Pipeline

### 1. Text becomes token IDs

For simplicity, the script treats each character as a token and builds a vocabulary from the sample text. The vocabulary maps characters to integer IDs. Production LLMs usually use model-specific subword tokenizers; character-level tokens are easier to inspect but inefficient for real language.

### 2. Inputs and targets are shifted

The model receives a fixed-length window of token IDs. Its target is the same window shifted one character to the right. If the input is `the c`, the targets are `he ca`: each position learns to predict the next character.

### 3. Token and position embeddings

An embedding table maps each token ID to a learned vector. A position embedding adds information about where a character occurs. Without position information, attention alone does not know token order.

### 4. Causal self-attention

The model uses multi-head self-attention with a causal mask. The mask prevents a position from using later characters to predict its target. A residual connection and a small feed-forward network complete this single transformer block.

### 5. Loss and parameter updates

The model produces a score (**logit**) for every vocabulary character at every position. Cross-entropy compares those scores with the correct next-character targets. `loss.backward()` computes gradients; Adam updates the model's parameters. The loop repeats over batches.

### 6. Validation and generation

The script measures training and validation loss to show whether next-character prediction is improving. At generation time, it takes the last context window, selects the highest-scoring next character, appends it, and repeats.

Greedy generation is deterministic and simple to inspect. It can be repetitive and is not the only decoding strategy. A tiny corpus and short training run will produce toy text, not useful general knowledge.

## Read the Results Carefully

- Falling training loss means the model is fitting the training examples; it does not prove broad language ability.
- Validation loss is only a meaningful generalization estimate when the validation text is representative and independent. This repeated toy corpus is for mechanics, not a serious benchmark.
- Generated output may look patterned because the corpus contains repeated simple sentences.
- A real LLM uses far more text, parameters, training steps, careful data processing, and evaluation. It still uses the same broad next-token training idea.

## Try These Changes

Change one setting at a time and write down what you expect before running:

1. Reduce `block_size`. How much preceding context can each prediction use?
2. Change `embedding_size` or `head_count` while keeping the embedding size divisible by the number of heads.
3. Train for fewer or more steps. Compare training and validation loss.
4. Change the generation method from greedy selection to sampling, then compare how outputs vary.
5. Replace the toy text with a small, permitted text corpus. Keep training and validation portions separate and remove sensitive data.

## Self-Check

1. **Why are targets shifted by one token?**
   **Answer:** The objective is to predict the next token from the preceding context.
2. **What does the causal mask prevent?**
   **Answer:** It prevents each position from attending to future tokens that would reveal its target.
3. **Is the model an LLM because it uses a transformer block?**
   **Answer:** No. It is a tiny model with a tiny corpus. Architecture is only one part of what makes a large language model.
4. **What do training and validation loss tell you here?**
   **Answer:** They indicate next-character prediction error on their respective toy splits. They do not measure general language ability.
