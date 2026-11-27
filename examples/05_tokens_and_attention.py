"""Show token IDs, next-token pairs, and causal self-attention with PyTorch."""

import torch
from torch import nn


torch.manual_seed(7)

# Deliberately simple tokenizer: real LLMs use model-specific subword tokenizers.
text = "the cat sat on the mat"
tokens = text.split()
vocabulary = {token: index for index, token in enumerate(dict.fromkeys(tokens))}
token_ids = [vocabulary[token] for token in tokens]

# Each input position is trained to predict the following token.
input_ids = torch.tensor([token_ids[:-1]])
target_ids = torch.tensor([token_ids[1:]])

embedding_size = 8
embedding = nn.Embedding(len(vocabulary), embedding_size)
query_layer = nn.Linear(embedding_size, embedding_size, bias=False)
key_layer = nn.Linear(embedding_size, embedding_size, bias=False)
value_layer = nn.Linear(embedding_size, embedding_size, bias=False)

embedded_tokens = embedding(input_ids)
queries = query_layer(embedded_tokens)
keys = key_layer(embedded_tokens)
values = value_layer(embedded_tokens)

scores = queries @ keys.transpose(-2, -1) / embedding_size**0.5
sequence_length = input_ids.shape[1]
future_positions = torch.triu(
    torch.ones(sequence_length, sequence_length, dtype=torch.bool),
    diagonal=1,
)
scores = scores.masked_fill(future_positions, float("-inf"))
attention_weights = torch.softmax(scores, dim=-1)
context = attention_weights @ values

print("Tokens:       ", tokens)
print("Token IDs:    ", token_ids)
print("Input shape:  ", tuple(input_ids.shape))
print("Target shape:", tuple(target_ids.shape))
print("Attention shape:", tuple(attention_weights.shape))
print("Context shape:  ", tuple(context.shape))
print("First attention row:", attention_weights[0, 0].tolist())
print("The first position has zero attention to all future positions.")
print("Weights are random: this illustrates the calculation, not a trained LLM.")
