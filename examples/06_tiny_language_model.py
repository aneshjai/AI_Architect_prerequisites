"""Train a tiny character-level next-token model with one transformer block."""

import torch
from torch import nn
from torch.nn import functional as F


def get_batch(source, context_size, examples_per_batch):
    """Return aligned input and next-character target windows."""
    starts = torch.randint(
        len(source) - context_size - 1,
        (examples_per_batch,),
    )
    input_batch = torch.stack(
        [source[start : start + context_size] for start in starts]
    )
    target_batch = torch.stack(
        [source[start + 1 : start + context_size + 1] for start in starts]
    )
    return input_batch, target_batch


class TinyLanguageModel(nn.Module):
    def __init__(self, vocabulary_size, context_size, embedding_size, head_count):
        super().__init__()
        self.context_size = context_size
        self.vocabulary_size = vocabulary_size
        self.token_embedding = nn.Embedding(vocabulary_size, embedding_size)
        self.position_embedding = nn.Embedding(context_size, embedding_size)
        self.attention = nn.MultiheadAttention(
            embed_dim=embedding_size,
            num_heads=head_count,
            batch_first=True,
        )
        self.attention_norm = nn.LayerNorm(embedding_size)
        self.feed_forward = nn.Sequential(
            nn.Linear(embedding_size, 4 * embedding_size),
            nn.GELU(),
            nn.Linear(4 * embedding_size, embedding_size),
        )
        self.output_norm = nn.LayerNorm(embedding_size)
        self.language_head = nn.Linear(embedding_size, vocabulary_size)

    def forward(self, token_ids, target_ids=None):
        _, sequence_length = token_ids.shape
        positions = torch.arange(sequence_length, device=token_ids.device)
        values = self.token_embedding(token_ids) + self.position_embedding(positions)

        # True entries prevent a position from attending to later positions.
        causal_mask = torch.triu(
            torch.ones(sequence_length, sequence_length, dtype=torch.bool),
            diagonal=1,
        )
        attended, _ = self.attention(
            values,
            values,
            values,
            attn_mask=causal_mask,
            need_weights=False,
        )
        values = self.attention_norm(values + attended)
        values = self.output_norm(values + self.feed_forward(values))
        logits = self.language_head(values)

        loss_value = None
        if target_ids is not None:
            loss_value = F.cross_entropy(
                logits.reshape(-1, self.vocabulary_size),
                target_ids.reshape(-1),
            )
        return logits, loss_value

    @torch.no_grad()
    def generate(self, starting_ids, new_token_count):
        for _ in range(new_token_count):
            context = starting_ids[:, -self.context_size :]
            logits, _ = self(context)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            starting_ids = torch.cat((starting_ids, next_token), dim=1)
        return starting_ids


def average_loss(model_to_evaluate, source, context_size, examples_per_batch, batches=10):
    model_to_evaluate.eval()
    losses = []
    with torch.no_grad():
        for _ in range(batches):
            input_batch, target_batch = get_batch(
                source,
                context_size,
                examples_per_batch,
            )
            _, loss_value = model_to_evaluate(input_batch, target_batch)
            losses.append(loss_value.item())
    model_to_evaluate.train()
    return sum(losses) / len(losses)


def main():
    torch.manual_seed(21)

    text = (
        "the cat sat on the mat.\n"
        "the dog sat by the door.\n"
        "the cat saw the dog.\n"
        "the dog ran to the yard.\n"
    ) * 30

    vocabulary = sorted(set(text))
    token_to_id = {token: index for index, token in enumerate(vocabulary)}
    id_to_token = {index: token for token, index in token_to_id.items()}
    token_data = torch.tensor(
        [token_to_id[token] for token in text],
        dtype=torch.long,
    )

    split_at = int(0.9 * len(token_data))
    training_data = token_data[:split_at]
    validation_data = token_data[split_at:]

    examples_per_batch = 16
    context_size = 24
    embedding_size = 32
    head_count = 4
    training_steps = 300

    model_to_train = TinyLanguageModel(
        len(vocabulary),
        context_size,
        embedding_size,
        head_count,
    )
    optimizer = torch.optim.AdamW(model_to_train.parameters(), lr=1e-3)

    for step in range(training_steps):
        input_batch, target_batch = get_batch(
            training_data,
            context_size,
            examples_per_batch,
        )
        _, loss_value = model_to_train(input_batch, target_batch)
        optimizer.zero_grad(set_to_none=True)
        loss_value.backward()
        optimizer.step()

        if step % 100 == 0 or step == training_steps - 1:
            train_loss = average_loss(
                model_to_train,
                training_data,
                context_size,
                examples_per_batch,
            )
            validation_loss = average_loss(
                model_to_train,
                validation_data,
                context_size,
                examples_per_batch,
            )
            print(
                f"step {step:3d}: train loss={train_loss:.3f}, "
                f"validation loss={validation_loss:.3f}"
            )

    prompt = torch.tensor([[token_to_id["t"]]], dtype=torch.long)
    generated_ids = model_to_train.generate(prompt, new_token_count=120)[0].tolist()
    print("\nGenerated sample:")
    print("".join(id_to_token[token_id] for token_id in generated_ids))
    print("\nThis tiny character model demonstrates mechanics; it is not an LLM.")


if __name__ == "__main__":
    main()
