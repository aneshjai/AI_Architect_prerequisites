# Self-Supervised Learning: Creating Targets from the Data

## Chapter Goals

By the end, you should be able to explain how a model can train without human-provided task labels, trace a masked-token example, distinguish pretraining from fine-tuning, and identify limits of learned representations.

Companion code: [Unlabeled-learning examples](examples/02_unlabeled_learning.py).

## 1. The Practical Problem

A company has millions of text messages but only a small number tagged with useful categories. The raw messages contain structure: words occur in context, sentences follow patterns, and related expressions appear in similar situations. Can a model learn from the raw messages before anyone labels them?

**Self-supervised learning** creates a training target from the input data itself. The model learns to solve a constructed task, then the learned representations may be reused for another task.

## 2. The Core Idea

In ordinary supervised learning, people or another process provide targets such as `spam` or `billing`. In self-supervised learning, the data itself supplies the target. A training objective hides, transforms, or relates parts of the input and asks the model to predict or compare them.

This is still a learning signal. “No human labels” does not mean “no targets” or “no objective.” The targets are generated from the data and the training design.

A **representation** is an internal numerical description of an example that a model can use for later predictions. In language models, representations can encode patterns in words and context; in image models, they can encode visual structure. They are useful only to the extent that they support the later task.

## 3. Worked Example: Predicting a Hidden Word

Take the sentence:

> “The courier left the parcel at the ___.”

During training, hide `door` and ask the model to predict the missing token from surrounding words. The original word is the target, extracted directly from the sentence. Across many examples, the model learns patterns of language without requiring a person to label each sentence as a category.

The objective is not the same as answering every downstream question. The model may next be fine-tuned to classify support requests, but successful word prediction alone does not guarantee that it will classify those requests reliably.

## 4. Other Common Training Signals

### Masked Prediction

Hide parts of an input and predict them from the visible context. This is common for text and can also be adapted to images or other structured data.

### Next-Step Prediction

Use earlier tokens or observations to predict what comes next. A language model trained this way learns statistical sequence patterns. This does not mean it has verified every fact it can produce.

### Contrastive Learning

Create two views of the same example, such as two plausible crops of one image, and train the model to represent those views similarly while distinguishing them from views of other examples. The quality of the result depends on choosing transformations and comparisons that preserve task-relevant meaning.

In technical terms, the model maps each view to an **embedding**, a vector representation. A contrastive loss encourages embeddings from related views to have higher similarity than unrelated views. The method depends on how positive pairs and negative examples are constructed; false negatives or invalid image transformations can teach the wrong relationships.

### Representative Objectives and Models

A **transformer** is a neural-network architecture that uses attention to combine information from different input positions. It is widely used for text and is also used for images and other sequences.

| Objective or model family | Training signal | Example use |
| --- | --- | --- |
| Masked language modeling, used by BERT-style encoders | Predict selected tokens hidden from the surrounding text | Start with a text encoder for document classification, extraction, or semantic search, then adapt and evaluate it |
| Causal next-token prediction, used by GPT-style decoder models | Predict the next token from earlier tokens | Learn general text continuation and adapt the model for language tasks; generated claims still require verification |
| Contrastive image learning, such as SimCLR | Bring embeddings of two views of one image together and separate views of different images | Pretrain a visual encoder when image labels are scarce, then fine-tune for recognition |
| Masked image modeling, such as MAE | Reconstruct or predict image patches hidden from the model | Learn visual representations from large unlabeled image collections |

These names identify families of objectives, not a guarantee of performance. Check the current model's input format, license, compute needs, pretraining data, and task-specific evaluation before choosing it.

### Loss Intuition

For masked-token prediction, the model produces a probability distribution over vocabulary tokens at each masked position. A cross-entropy loss penalizes low probability assigned to the original token. Causal next-token models use the same basic idea at each position, but only condition on earlier tokens. The training objective sums or averages these token-level errors over many examples.

The objective rewards predicting patterns in the training data. It does not directly reward factual correctness, safe behavior, or suitability for a downstream task unless those are represented in training and evaluation.

## 5. Pretraining and Reuse

A common workflow has two stages:

1. **Pretraining:** learn from a large collection of unlabeled data using a self-supervised objective.
2. **Downstream adaptation:** use the resulting model for a specific task, either by fine-tuning its parameters on labeled examples or by using its representation as input to another model.

**Fine-tuning** means continuing training on examples for a target task. Freezing the pretrained model and training only a small prediction layer is another option. The choice depends on data size, compute, model access, and performance needs.

### Choosing an Adaptation Strategy

- **Feature extraction:** keep the pretrained encoder fixed, convert examples to embeddings, and train a small classifier. Try this when labeled data or compute is limited and the pretrained representation seems relevant.
- **Fine-tuning:** update some or all pretrained parameters using labeled task examples. Try this when the task differs enough from generic pretraining and there are suitable labels and compute. Use a smaller learning rate than from-scratch training as a common starting practice, then validate rather than assuming.
- **Prompting or task instructions:** use a pretrained generative model without updating its weights. This can be quick to test, but evaluate against representative examples and account for inference cost and output variability.

For a small image dataset, transfer learning from a pretrained image encoder is often a practical first experiment. For a small text classification dataset, compare a simple TF-IDF plus logistic-regression baseline with a pretrained transformer. A more complex pretrained model should earn its cost through measured improvement.

## 6. Where It Is Used

Self-supervised learning is common when raw data is abundant but high-quality labels are expensive. Applications include:

- Learning language representations from text before adapting to classification, search, or question-answering tasks.
- Learning image representations from large image collections before adapting to recognition tasks.
- Learning audio representations from recordings before speech or sound classification.
- Learning representations from scientific or sensor data where labels require expert work.

The pretrained data should be relevant and appropriately governed. Large-scale pretraining does not automatically make a model accurate, unbiased, or suitable for a particular user group.

## 7. How It Differs from Other Learning Settings

- **Supervised:** target answers are supplied for the task, such as a message's category.
- **Self-supervised:** training targets are derived from the input data, such as a hidden word.
- **Semi-supervised:** a smaller set of human-labeled task examples is combined with additional unlabeled examples.
- **Unsupervised:** a broad term for learning structure without supplied task labels; self-supervised learning is often grouped under it, though terminology varies by field.

Self-supervised pretraining is often followed by supervised fine-tuning, so a complete system may use more than one learning setting.

## 8. Common Mistakes and Limitations

- **Assuming the pretext task equals the real task.** Predicting missing words is not the same as following instructions, judging correctness, or classifying a domain-specific document.
- **Assuming representations are neutral.** They can reflect patterns, omissions, and biases in the pretraining data.
- **Ignoring data rights and privacy.** Raw data still needs appropriate permission, security, and retention controls.
- **Choosing harmful transformations.** If an image augmentation changes the label-relevant content, the training signal becomes inconsistent.
- **Assuming more pretraining data guarantees better downstream results.** Data quality, diversity, objective, and adaptation all matter.
- **Confusing fluency with truth.** A model can produce a plausible continuation without verifying factual claims.

## 9. Review

**Takeaway:** Self-supervised learning builds its training targets from the input data, often to learn representations that can later be adapted to specific tasks.

1. **Question:** Where does the target come from in masked-word prediction?
   **Answer:** From the original text: the hidden word is known from the input before masking.
2. **Question:** Does self-supervised pretraining by itself prove a model will perform well on a specific classification task?
   **Answer:** No. The representation must be evaluated and adapted for that task.
3. **Question:** What is fine-tuning?
   **Answer:** Continuing to train a pretrained model on data for a specific downstream task.
4. **Question:** Can self-supervised and supervised learning appear in one project?
   **Answer:** Yes. A model may first learn from raw data and then be fine-tuned with labeled examples.
