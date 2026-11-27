# Training and Adapting Language Models

This chapter follows a language model from raw text to a model adapted for a task. It distinguishes pretraining, supervised fine-tuning, and preference alignment.

## 1. Pretraining: Learn from Large Text Collections

Many generative LLMs are **pretrained** on large collections of text using self-supervised next-token prediction. For a token sequence $x_1, x_2, \ldots, x_T$, the model estimates each token from the preceding tokens. A simplified objective is:

$$
L(\theta) = -\frac{1}{T}\sum_{t=1}^{T} \log p_\theta(x_t \mid x_{<t})
$$
Continue to the [RAG chapters](18-rag-data-and-embeddings.md) for chunking, embeddings, vector stores, retrieval, and evaluation.



Here $\theta$ represents learned parameters, and $x_{<t}$ means the tokens before position $t$. The negative log probability is a cross-entropy loss: the model is penalized when it assigns low probability to the actual next token.

During training, the correct previous tokens are usually supplied to predict later tokens; this is called **teacher forcing**. The model calculates loss, backpropagates gradients, and an optimizer updates parameters, as in other neural networks. The training material does not imply that the model has verified the facts it contains.

## 2. Data Quality and Training Splits

Pretraining data can include books, web pages, code, or other text, subject to legal, privacy, and quality constraints. Duplicate content can cause memorization and inflate evaluations. Toxic, incorrect, or unrepresentative text can influence model behavior.

Training, validation, and test data still matter. A validation set helps compare checkpoints and settings; a held-out test set estimates performance after choices are finished. Avoid evaluation examples leaking into pretraining or fine-tuning. Data deduplication and exact training-data provenance can be challenging at large scale, which is one reason model behavior can be difficult to fully characterize.

Pretraining an LLM from scratch typically requires substantial data, compute, engineering, and evaluation. Beginners usually learn more by using a pretrained model and adapting it on a small, well-defined task.

## 3. Fine-Tuning for a Task

**Fine-tuning** continues training a pretrained model on a smaller task-specific dataset. The broad language patterns are already represented in its parameters; fine-tuning adjusts the model toward a target domain or behavior.

A common task-adaptation method is **supervised fine-tuning (SFT)**: provide input-output examples and train the model to produce the desired output. For an assistant, examples may contain a request and a high-quality response. Data quality, diversity, and consistent formatting matter.

Full fine-tuning changes many or all model parameters. **Parameter-efficient fine-tuning** methods, such as low-rank adapters (LoRA), train a smaller set of added parameters while keeping most base parameters fixed. These methods reduce trainable parameter and storage needs, though they do not eliminate data, evaluation, or inference costs.

## 4. Preference Alignment

An instruction-following model may be further trained to prefer responses people judge more useful or appropriate. Two broad approaches are:

- **RLHF (reinforcement learning from human feedback):** collect preference judgments, train a reward model or otherwise encode preferences, then optimize the language model against that signal.
- **Direct preference optimization (DPO):** train from preferred and less-preferred response pairs without a separate online reinforcement-learning loop in its basic formulation.

These methods use preference data as an imperfect proxy for desired behavior. They can improve some behaviors but do not guarantee truth, fairness, or safety. Poorly designed or narrow preference data can create new weaknesses.

## 5. Fine-Tuning, Prompting, and Retrieval Are Different

| Method | What changes or is added | Useful when | Limitation |
| --- | --- | --- | --- |
| Prompting | Instructions and examples in the input; model weights stay fixed | You need to test a task quickly or provide context for one request | Context is limited; behavior can vary and prompts do not permanently teach the model |
| Fine-tuning | Model parameters or adapter parameters | You need a repeatable style, format, or task behavior and have suitable examples | Requires training/evaluation and does not reliably add up-to-date factual knowledge |
| Retrieval-augmented generation (RAG) | Relevant external documents are retrieved and placed in the prompt | Answers should use a changing or private knowledge collection | Retrieval may miss or return poor evidence; the model can still misread it |

Use retrieval when the task needs current or source-grounded knowledge. Consider fine-tuning for repeated behavior or format changes. The two can be combined. Neither is a substitute for evaluation or access controls.

Continue to the [RAG chapters](18-rag-data-and-embeddings.md) for chunking, embeddings, vector stores, retrieval, and evaluation.

## Review

**Takeaway:** LLMs commonly learn broad text patterns through self-supervised pretraining, then may be adapted with instructions, labeled examples, preference data, or retrieved information.

1. **Question:** What is the next-token pretraining target?
   **Answer:** The next token already present in the training sequence.
2. **Question:** Does fine-tuning guarantee that new factual information will be remembered reliably?
   **Answer:** No. Fine-tuning changes model behavior but is not a dependable replacement for a searchable, updateable knowledge source.
3. **Question:** When is retrieval useful?
   **Answer:** When answers should be grounded in external information that changes or must be cited, provided the retrieval and access process is sound.
4. **Question:** Does preference alignment guarantee safe or correct responses?
   **Answer:** No. It optimizes against imperfect preference signals and must be evaluated for its intended use.
