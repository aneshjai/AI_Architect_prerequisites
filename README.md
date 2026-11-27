# AI, ML, LLM, and RAG: A Step-by-Step Learning Path

## The Destination

This material takes a beginner from the basic idea of learning from data to understanding and building a simple retrieval-augmented generation (RAG) pipeline. It connects AI, machine learning, neural networks, language models, LLMs, and retrieval in the order they depend on each other.

The goal is not to train a production LLM from scratch. The goal is to understand the concepts, train a tiny language model, use a pretrained LLM conceptually, and see how approved documents can be retrieved as evidence for an answer.

## Before You Start

Know basic Python: variables, functions, loops, lists, dictionaries, and imports. If these are unfamiliar, start with the [PyTorch course prerequisites](../AI_Architect-1_coreAI/1_pytorch_intro_some_basics/prerequisites_and_setup.md). Basic arithmetic and reading simple graphs are enough to begin; vectors, tensors, gradients, and probability are introduced in the path.

## Core Route

Start with the AI/ML overview, then study the common learning paradigms before neural-network architectures. Each checkpoint is a quick test of readiness, not a requirement to memorize every equation.

| Stage | Learn | Checkpoint before continuing |
| --- | --- | --- |
| 1. Frame the problem | [AI and ML basics](01-ai-and-problem-framing.md): features, targets, models, learning signals, training, and inference | Explain what information a model receives, what it predicts, and what feedback it learns from |
| 2. Represent data | [Data and essential math](02-data-and-math.md): vectors, matrices, tensor shapes, weighted sums, scaling, gradients | Read a tensor shape and explain how a feature's weight changes a prediction |
| 3. Learn from examples | [Supervised learning](03-supervised-learning.md): regression, classification, baseline models, and model choice | Given a task and labeled examples, identify the target and choose regression or classification |
| 4. Check whether learning worked | [Evaluation and generalization](04-evaluation-and-generalization.md): train/validation/test, leakage, bias-variance, metrics, and calibration | Explain why the test set is held back and choose a metric based on error costs |
| 5. Explore without labels | [Unsupervised learning](05-unsupervised-learning.md): clustering, dimensionality reduction, and anomaly detection | Explain what a cluster represents and why it is not automatically a true category |
| 6. Combine a few labels with more data | [Semi-supervised learning](06-semi-supervised-learning.md): labeled and unlabeled examples for one task | Explain pseudo-labeling and why incorrect pseudo-labels can reinforce errors |
| 7. Learn targets from raw data | [Self-supervised learning](07-self-supervised-learning.md): construct training targets from the input itself | Explain how next-token targets can be created without manual labels |
| 8. Learn from actions | [Reinforcement learning](08-reinforcement-learning.md): states, actions, rewards, and sequential decisions | Describe the agent-environment loop and why reward design matters |
| 9. Choose a learning approach | [Choosing a learning approach](09-choosing-a-learning-approach.md): compare feedback types and model choices | Given a task and its feedback, justify a suitable starting approach |
| 10. Understand neural networks | [Neural networks and training](10-neural-networks-and-training.md): layers, activations, logits, losses, gradients, optimizers | Describe one training step from prediction through parameter update |
| 11. Practice with PyTorch | [PyTorch implementation checkpoint](11-pytorch-implementation-checkpoint.md): first network, tensors, and training loop | Run a small supervised model and identify its input shape, loss, gradients, and optimizer; image/CNN stages are optional |
| 12. Learn classical NLP | [NLP foundations](12-nlp-foundations.md): text tasks, normalization, bag-of-words, n-grams, TF-IDF, and sequence intuition | Explain how a message becomes lexical features and why TF-IDF is not a semantic embedding |
| 13. Represent language for LMs | [Language-model foundations](13-language-model-foundations.md): tokens, IDs, embeddings, sequences, context, and next-token prediction | Explain how text becomes token IDs and how a context is paired with its next-token target |
| 14. Understand transformer architecture | [Attention and transformers](14-attention-and-transformers.md): query/key/value, causal masks, positions, transformer blocks | Explain why causal attention masks future tokens |
| 15. Train a small language model | [Tiny language-model lab](15-tiny-language-model-lab.md): next-token loss, attention, validation, generation | Run the toy model and explain what its training and validation losses do and do not prove |
| 16. Scale the idea to LLMs | [Training and adapting LLMs](16-training-and-adapting-llms.md): pretraining, fine-tuning, preference alignment, retrieval vs training | Distinguish pretraining, fine-tuning, prompting, and retrieval |
| 17. Call and test an LLM | [Using and evaluating LLMs](17-using-and-evaluating-llms.md): inference, API request/response, prompting, decoding, evaluation, limitations | Describe a model request, protect credentials, handle failure, and explain why fluent output is not proof of correctness |
| 18. Prepare knowledge for RAG | [RAG data and embeddings](18-rag-data-and-embeddings.md): parsing, chunks, metadata, sparse/dense embeddings | Trace a source document into chunks and explain what an embedding represents |
| 19. Retrieve evidence | [Vector stores and retrieval](19-vector-stores-and-retrieval.md): vector stores, similarity, filters, hybrid search, reranking | Explain how a query retrieves candidate chunks and why similarity is not a truth score |
| 20. Assemble the RAG application | [Building a RAG pipeline](20-building-a-rag-pipeline.md): indexing, retrieval, prompt assembly, citations | Trace a user question through retrieval to a cited response |
| 21. Evaluate and operate RAG | [Evaluating and operating RAG](21-evaluating-and-operating-rag.md): Recall@k, answer grounding, security, freshness, monitoring | Diagnose whether a failure came from retrieval, generation, citations, or permissions |

Stages 5–9 complete the introductory survey of ML learning paradigms before the course turns to model architectures. For a direct LLM route, unsupervised, semi-supervised, and reinforcement learning can be skimmed; self-supervised learning is directly relevant to language-model pretraining.

### Optional Supporting Topic

- [Images and responsible use](22-images-and-responsible-use.md): image tensors, CNNs, batch normalization, and model limits.

The longer reference material below remains available as a compact overview. Use the linked chapters for the fuller learning path and revision.

## Runnable Python Examples

The examples use small synthetic datasets so they run without downloading data. Install the listed packages from this directory, then run a script with Python 3.9 or newer:

```bash
python3 -m pip install -r examples/requirements.txt
python3 examples/01_training_and_evaluation.py
python3 examples/02_text_classification.py
python3 examples/03_unlabeled_learning.py
python3 examples/04_q_learning.py
python3 examples/07_rag_retrieval_demo.py
```

| Script | Concepts demonstrated |
| --- | --- |
| [Training and evaluation](examples/01_training_and_evaluation.py) | Train/validation/test splits, threshold selection, confusion-matrix metrics, regression metrics, and model complexity |
| [Text classification](examples/02_text_classification.py) | TF-IDF unigrams/bigrams, logistic regression, and per-class precision/recall/F1 |
| [Unlabeled learning](examples/03_unlabeled_learning.py) | K-means, PCA, pseudo-labeling, and creating a self-supervised target from text |
| [Q-learning](examples/04_q_learning.py) | States, actions, rewards, exploration, and a tabular Q-value update |
| [Tokens and attention](examples/05_tokens_and_attention.py) | Token IDs, next-token input/target pairs, embeddings, causal masks, and attention tensor shapes |
| [Tiny language model](examples/06_tiny_language_model.py) | Character tokens, next-token targets, causal attention, cross-entropy, optimizer steps, validation loss, and greedy generation |
| [RAG retrieval demo](examples/07_rag_retrieval_demo.py) | Chunking, TF-IDF vector indexing, metadata access filtering, similarity ranking, and grounded prompt assembly |

The examples are teaching demonstrations, not production templates. Synthetic scores do not establish that a method is suitable for real data.

The RAG demo uses the scikit-learn requirements above and runs locally without a model or vector database. It demonstrates lexical vector retrieval, not dense semantic search.

The transformer mechanics example uses PyTorch separately from the scikit-learn examples. Install it using the [official selector](https://pytorch.org/get-started/locally/) for your operating system and hardware. For a standard pip setup, the optional requirement file is also available. Then run:

```bash
python3 -m pip install -r examples/llm-requirements.txt
python3 examples/05_tokens_and_attention.py
python3 examples/06_tiny_language_model.py
```

The attention script uses random weights to demonstrate token IDs and tensor shapes. The tiny-model script trains a small character-level model on built-in toy text; neither is an LLM or a substitute for large-scale pretraining.

---

## 1. AI, Machine Learning, and Deep Learning

Imagine building a system to distinguish handwritten digits. You could write explicit rules for every possible shape of a `7`, but handwriting varies enormously. A machine-learning model instead learns patterns from examples.

| Term | What it means | Example |
| --- | --- | --- |
| **Artificial intelligence (AI)** | A broad field concerned with systems performing tasks associated with intelligence | Recognizing speech or planning a route |
| **Machine learning (ML)** | A way to learn patterns from data rather than specifying every decision rule | Learning which features distinguish handwritten digits |
| **Deep learning** | ML using neural networks with multiple layers | Learning image features through a convolutional neural network |
| **PyTorch** | A software library for building and training models | Implementing a neural network and calculating gradients |

Deep learning is one approach within machine learning, and machine learning is one part of AI. A neural network is not automatically the best solution for every task: a simpler model may be easier to train, explain, and maintain.

### Main Learning Settings

- **Supervised learning:** examples have known answers. Predict a delivery time from past deliveries or a digit from a labeled image.
- **Unsupervised learning:** examples do not have task labels. Explore patterns or group similar records.
- **Reinforcement learning:** an agent takes actions, receives feedback through rewards, and learns a strategy over time.

The PyTorch course mainly uses **supervised learning**.

> **Remember:** the learning setting describes the feedback available, not a particular software library.

## 2. Define the Prediction Problem

For a delivery-time model, the **input** might include distance and dispatch time. The **target** is the actual time in minutes. One recorded delivery and its target form an **example**.

| Concept | Meaning |
| --- | --- |
| **Feature** | Input information available when the prediction is made |
| **Target or label** | The answer the model is trained to predict |
| **Dataset** | A collection of examples |
| **Model** | A function that turns inputs into predictions |
| **Parameter** | A value the model learns from training data |
| **Hyperparameter** | A choice made for the learning process, such as learning rate or batch size |
| **Training** | Adjusting parameters using examples and a loss function |
| **Inference** | Using a trained model to make predictions |
| **Generalization** | Performing well on relevant examples not used for training |

### Regression or Classification?

- **Regression** predicts a continuous quantity: delivery time, temperature, or price.
- **Classification** predicts a category: a digit from `0` to `9`, or whether an image belongs to one class or another.

A good problem definition also states the intended user, what data will be available, and what kinds of mistakes matter. A prediction is only useful if it answers the right question.

### Quick Check

If the goal is to predict delivery time before a trip begins, is the actual delivery time a feature or a target? Why must every feature be available before the prediction?

## 3. Math: Read the Shape of the Data

You do not need advanced mathematics to begin, but these ideas make model inputs and outputs easier to understand.

### Numbers, Vectors, Matrices, and Tensors

- A **scalar** is one number, such as a delivery time of 20 minutes.
- A **vector** is an ordered list, such as `[distance, dispatch hour]`.
- A **matrix** is a grid of numbers: rows can represent deliveries and columns can represent features.
- A **tensor** generalizes these arrangements to more dimensions, such as a batch of images.

The **shape** tells you how many values appear along each dimension. For example, `[32, 1, 28, 28]` can represent 32 grayscale images, each with one channel, 28 rows, and 28 columns. Shapes matter because a model must receive the arrangement it expects.

### Weighted Sums

A model can combine inputs by multiplying each feature by a **weight** and adding the results. A simple delivery-time model might be written as:

$$
\text{predicted time} = w \times \text{distance} + b
$$

Here $w$ controls how the prediction changes with distance, and $b$ is the intercept. During training, the model adjusts these parameters. A weight is an association learned by the model; it does not by itself prove a cause.

### Averages and Variation

The **mean** is the average of a set of values. The **standard deviation** describes their spread around the mean. These help us inspect data and put features on comparable scales.

For example, distance might range from 1 to 20 miles while time is measured in minutes. Standardization commonly subtracts a feature's mean and divides by its standard deviation. Calculate those statistics from training data, then reuse them for validation, test, and future inputs. Do not divide by zero if a feature has no variation.

## 4. Functions, Slopes, and Gradients

A **function** maps an input to an output. A model is a function whose behavior depends on its parameters. For a simple straight line, the **slope** tells us how much the output changes when the input changes.

During training we ask a different question: *if I change a parameter slightly, how will the model's error change?* A **gradient** describes that local change. Its sign indicates a direction of increase, and its magnitude indicates sensitivity at the current values.

When a prediction passes through several layers, the **chain rule** connects the effect of changes across those steps. **Backpropagation** uses that idea to compute gradients efficiently. PyTorch performs the calculation automatically; understanding the direction and purpose is enough for the first lessons.

> **Remember:** a gradient describes sensitivity; an optimizer uses gradients to decide how to update parameters.

## 5. Probability and Uncertainty

Probabilities range from 0 to 1. A classification model may assign scores to possible classes and convert them into probabilities, such as 0.7 for one digit and 0.3 for another in a two-class example.

A probability is not the same as certainty. A model can be confidently wrong, particularly when new data differs from training data. A 90% predicted probability is only useful as a confidence estimate if the model is reasonably **calibrated** for the setting where it is used.

Also consider the **base rate**: if a condition is rare, a high overall accuracy can hide many missed cases or false alarms. Choose evaluation measures based on the problem, not just the largest-looking score.

## 6. Neural Networks: From Inputs to Outputs

A neural network combines layers of simple operations. Each layer receives values, performs a calculation, and passes its result to the next layer. The final output depends on the task: one number for delivery-time regression or one score per class for multi-class digit recognition.

### Why Activation Functions Matter

Consider delivery time versus distance. A straight line assumes each extra mile changes the predicted time by the same amount. Real patterns can bend: city streets and faster roads may have different effects. Stacking only linear layers still produces a linear transformation, so extra layers alone do not add those bends.

An **activation function** introduces nonlinearity between layers. ReLU, for example, returns zero for negative inputs and the input itself for positive values. Networks can combine such pieces to represent more complex relationships. The model still needs relevant input data: it cannot directly account for traffic that is not represented in its features.

### Scores, Probabilities, and Labels

For classification, the last layer often returns raw scores called **logits**. The highest score identifies the predicted class. A softmax operation can convert multi-class logits to probabilities for interpretation. During training, the appropriate loss may expect raw logits rather than probabilities; the PyTorch course explains that interface.

## 7. The Training Loop

Suppose the actual delivery took 20 minutes and the model predicted 30. A **loss function** turns that mismatch into a value that the learning process can reduce. Mean squared error, for example, squares each prediction error and averages the results. Classification uses different losses because its outputs and targets have different meanings.

One training step typically follows this sequence:

1. **Predict:** pass a batch of inputs through the model.
2. **Measure:** compare predictions with targets using a loss.
3. **Differentiate:** calculate gradients for the model's parameters.
4. **Update:** an optimizer changes the parameters using those gradients.
5. **Repeat:** process further batches and revisit the data over multiple epochs.

A **batch** is a group of examples processed together. An **epoch** is one pass through the training dataset. The **learning rate** influences update size: too large can make learning unstable; too small can make it slow.

Loss and metrics are related but different. Loss guides the update; a metric such as accuracy or mean absolute error helps describe performance for the task.

## 8. Evaluation: Can It Handle New Examples?

Imagine a student memorizes the answers to practice questions. A perfect practice score does not prove they can answer a new question. A model needs the same kind of independent check.

| Data split | What it is for |
| --- | --- |
| **Training** | Learn model parameters and fit training-only preprocessing |
| **Validation** | Compare choices such as settings and checkpoints during development |
| **Test** | Assess the selected approach after those choices are finished |

**Data leakage** occurs when information that should be held back influences fitting or model selection. Examples include calculating normalization statistics on all splits or placing near-duplicate photos in both training and test sets. For related subjects or time-based data, choose a split that respects those relationships.

### Metrics Worth Knowing

- **Regression:** mean absolute error describes the average absolute error in the target's units; mean squared error emphasizes larger errors by squaring them.
- **Accuracy:** the fraction of classifications that are correct. It may be misleading when classes are imbalanced.
- **Precision:** of the examples predicted as a class, the fraction that truly belong to it.
- **Recall:** of the examples that truly belong to a class, the fraction correctly identified.
- **Confusion matrix:** a table showing how often each true class is predicted as each class.

The right metric depends on the cost of different mistakes. Inspect individual errors and class-level performance as well as an overall score.

## 9. Underfitting, Overfitting, and Regularization

- **Underfitting:** a model fails to capture useful patterns, often performing poorly on both training and validation examples.
- **Overfitting:** a model fits training examples much better than it performs on relevant unseen examples.

A widening gap between training and validation loss can suggest overfitting, but curves are clues, not proof. Data quality, split design, model size, and training settings also matter.

**Regularization** includes techniques that can improve generalization:

- **Dropout:** randomly zeroes some activations during training; it is disabled during normal evaluation.
- **Weight decay:** changes optimizer updates to generally discourage large weights.
- **Data augmentation:** applies plausible, label-preserving variations to training examples.
- **Early stopping:** ends training when the selected validation metric no longer improves according to a chosen rule.

Too much regularization can cause underfitting. Compare choices on validation data rather than assuming that a larger setting is always better.

## 10. Images and Convolutional Neural Networks

An image is made of pixels. A grayscale image usually has one channel; an RGB image has three color channels. Neighboring pixels form local patterns such as edges and textures.

A **convolutional neural network (CNN)** applies small learned filters across local image regions. Reusing the same filter at different locations helps detect a pattern wherever it appears. The filter responses form **feature maps**; later layers can combine simpler patterns into richer ones.

Common building blocks include:

- **Convolution:** learns local features.
- **Activation:** adds nonlinearity.
- **Pooling:** reduces spatial size, for example by taking a maximum in each small region.
- **Classifier:** turns the extracted features into output scores.
- **Batch normalization:** normalizes activations using batch statistics during training and normally running statistics during evaluation; it can help optimization but is not a guaranteed solution to overfitting.

Track how each layer changes the image shape. This makes later tensor-shape errors much easier to understand.

## 11. Responsible Use and Limits

A model learns from the examples and targets it receives. Incorrect labels, missing groups, historical bias, or data collected under different conditions can produce misleading results. Protect sensitive data, check whether you have permission to use a dataset, and evaluate performance across relevant groups when appropriate.

High accuracy does not make a model suitable for every decision. Consider the consequences of mistakes, communicate uncertainty, and use appropriate human review and domain safeguards for high-impact applications.

## Readiness Checklist

Before moving to the PyTorch folder, you should be able to answer these questions in your own words:

- What are a feature, a target, a model parameter, and a hyperparameter?
- How do regression and classification differ?
- What do a tensor's dimensions describe?
- Why does a neural network use nonlinear activations?
- What roles do loss, gradients, and an optimizer play during training?
- Why are training, validation, and test data kept separate?
- What is the difference between underfitting and overfitting?
- What do dropout and weight decay attempt to address?
- Why are convolutional layers useful for image data?

You do not need perfect answers or formal proofs. Use the questions to identify what deserves a second reading, then start with the [PyTorch course](../AI_Architect-1_coreAI/README.md).

## Open Learning Resources

- [Google Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course) for ML fundamentals and evaluation.
- [3Blue1Brown: Neural Networks](https://www.3blue1brown.com/topics/neural-networks) for visual explanations of neural networks and learning.
- [3Blue1Brown: Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra) for vectors, matrices, and transformations.
- [Deep Learning Book](https://www.deeplearningbook.org/) for more detailed mathematical and conceptual study.
- [PyTorch Learn the Basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html) for the next, hands-on stage.