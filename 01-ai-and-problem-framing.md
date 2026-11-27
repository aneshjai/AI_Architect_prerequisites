# AI and Problem Framing

Start here: before choosing a neural network, get clear about what problem the system should solve and what evidence it can learn from.

## 1. Artificial Intelligence, Machine Learning, and Deep Learning

### Why this matters

Suppose an inbox should separate spam from useful mail. Writing a rule for every possible spelling, sender, and message style quickly becomes brittle. A learning system can use examples of spam and non-spam to find useful patterns.

### What the terms mean

- **Artificial intelligence (AI)** is the broad area of building systems that perform tasks associated with intelligent behavior, such as recognizing speech or planning a route.
- **Machine learning (ML)** is one approach within AI: a program learns patterns from data instead of relying only on hand-written decision rules.
- ML includes many kinds of methods, such as linear regression, decision trees, and clustering. **Deep learning** is a family of ML methods that uses neural networks with multiple layers. It can learn useful representations from complex data such as images, audio, and text.

A neural network is not automatically the right choice. For a small, well-structured dataset, a simpler model may be easier to train, explain, and maintain.

### Small example

Give an ML model many messages marked `spam` or `not spam`. It may learn that certain combinations of words and sender patterns are associated with spam. The labels come from people or another trusted process; the model learns how to use the examples.

### Common mistakes and limits

- Treating AI, ML, and deep learning as synonyms. Deep learning is one kind of ML, and ML is one part of AI.
- Assuming a model understands a task as a person does. It learns statistical patterns from its training examples.
- Choosing a neural network before checking whether the data and problem call for one.

**Takeaway:** AI is the broad field; ML learns from data; deep learning uses multi-layer neural networks.

**Self-check:** Is every AI system a deep-learning system?

**Answer:** No. AI includes many methods, including rule-based systems. Deep learning is only one approach within ML.

## 2. How Machine Learning Learns

### Why this matters

It is easy to say that a model “learns from data,” but useful work depends on understanding what is supplied, what gets adjusted, and what the finished model does.

### How the process works

An **algorithm** is a procedure for learning or fitting a model. The **model** is the learned function that maps inputs to outputs. During **training**, a learning algorithm uses examples and an objective to choose model parameters. An **objective** (often implemented as a **loss function**) gives the learning procedure a way to measure how well its current model is doing. After training, **inference** means using the fitted model to make predictions on inputs.

The exact training signal depends on the learning setting in the next section. In supervised learning, for example, the algorithm can compare predictions with known answers. Training aims to find patterns that also work on new, relevant examples; merely memorizing the training examples is not enough.

### Small example

For spam detection, an algorithm might fit a decision-tree model using messages and their spam labels. Training adjusts the tree to reduce mistakes on the training examples. At inference time, the fitted tree receives a new message and predicts a category.

### Common mistakes and limits

- Treating the algorithm and model as the same thing: the algorithm is the fitting procedure; the model is what it produces.
- Thinking the model keeps learning automatically every time it makes a prediction. In ordinary inference, it uses its fitted parameters without updating them.
- Assuming training performance proves the model has learned a reusable pattern. Performance on data not used to fit it is needed to assess generalization.
- Assuming ML removes human choices. People still define the task, select data and objectives, and evaluate whether errors are acceptable.

**Takeaway:** A learning procedure fits a model from data; the fitted model is then used for inference.

**Self-check:** When a fitted spam model classifies a new message, is it training or inference?

**Answer:** Inference. The model is applying what it learned; it is not necessarily updating its parameters.

## 3. Learning Settings

### Why this matters

A system with known answers gets a different training signal from one that must find structure in unlabeled data or learn from rewards after taking actions. The kind of feedback helps determine how a learning problem is set up.

### How the settings work

- **Supervised learning** uses examples paired with known targets. The model learns to predict a target from input features; this is common for predicting a number or category.
- **Unsupervised learning** uses examples without supplied task targets to find structure, such as groups of similar customer records. A discovered group is not automatically meaningful; people need to assess it.
- **Semi-supervised learning** uses a smaller set of labeled examples together with a larger set of unlabeled examples. It can help when labels are expensive, but its value depends on whether the unlabeled data is relevant to the task.
- **Self-supervised learning** creates a training signal from the data itself. For example, a text model can hide a word and learn to predict it from the surrounding text. It is often treated as a form of unsupervised learning, though the terms are not used identically in every field.
- **Reinforcement learning** trains an **agent** to choose **actions** while interacting with an environment. The agent observes a **state** (its current situation), receives a **reward** or penalty, and learns a **policy** (a strategy for choosing actions) that aims to collect useful rewards over time.

These names describe how a system gets its learning signal. They are not model architectures: for example, deep learning can be used for supervised, self-supervised, or reinforcement learning. A project may also combine settings, such as pretraining with self-supervision and then fine-tuning with labeled examples.

### Small example

- **Supervised:** use past deliveries with recorded durations to predict duration for new deliveries.
- **Unsupervised:** group customer records when no group labels have been supplied.
- **Semi-supervised:** use a few support messages labeled by staff and many more unlabeled messages to improve a message classifier.
- **Self-supervised:** hide part of an unlabeled text message and train a model to predict the missing part.
- **Reinforcement:** let a simulated robot try actions and use rewards for reaching a goal to improve its strategy.

### Common mistakes and limits

- Assuming all data-based learning is supervised. Some methods use no supplied task labels, or create their own training signal.
- Confusing self-supervised learning with supervised learning that has human-provided labels. Its targets are constructed from the input data itself.
- Assuming reinforcement learning is simply supervised learning with a different loss. Its feedback depends on actions, rewards, and often delayed consequences.
- Assuming more unlabeled data always helps semi-supervised learning; unrelated or mismatched data can hurt.
- Expecting unsupervised groups to have an obvious meaning or to be the one “true” grouping of the data.

**Takeaway:** Identify where the training signal comes from: known answers, patterns or targets derived from data, or rewards from actions.

**Self-check:** A model hides a word in unlabeled text and learns to predict it. Which setting is this, and how is its target obtained?

**Answer:** Self-supervised learning. The target is taken from the text itself rather than supplied as a human label.

## 4. Define the Prediction Problem

### Why this matters

Imagine predicting delivery time before a courier departs. If the model is given information that only becomes available after delivery, it may score well in a test but cannot help at the moment a real prediction is needed.

### What the terms mean

- A **feature** is input information available when the prediction is made, such as distance or dispatch hour.
- A **target** (also called a **label**) is the answer the model should predict, such as actual delivery duration.
- An **example** is one input record and, for supervised learning, its target.
- A **dataset** is a collection of examples.
- A **model** is a function that maps inputs to predictions.
- A **parameter** is a value learned by the model during training, such as a weight.
- A **hyperparameter** is a setting chosen for the training process, such as learning rate or batch size.
- **Training** adjusts model parameters using examples and a learning objective. **Inference** uses the trained model to make predictions.
- **Generalization** is the ability to perform well on relevant examples that were not used to fit the model.

### Small example

| Distance | Dispatch hour | Actual minutes |
| ---: | ---: | ---: |
| 4 km | 11 | 18 |
| 9 km | 17 | 41 |

For a prediction made at dispatch, distance and dispatch hour can be features; actual minutes is the target. Predicting minutes is **regression**, because the target is a quantity. Predicting whether a delivery is late is **classification**, because the target is a category.

### Common mistakes and limits

- Using information unavailable at prediction time as a feature. This creates leakage and an unusable model.
- Confusing parameters with hyperparameters: the model learns parameters; a practitioner selects hyperparameters.
- Treating high training performance as proof of generalization. The model must be checked on appropriate held-out data.
- Forgetting to specify which errors matter. Predicting 40 minutes instead of 42 may be acceptable, while missing a safety-critical delay may not be.

**Takeaway:** Define the prediction moment, available features, target, and cost of mistakes before training.

**Self-check:** In the delivery example, is actual delivery duration a feature or a target when predicting before departure?

**Answer:** It is the target. It is not available before departure, so it cannot be used as an input feature for that prediction.

## 5. Regression and Classification

### Why this matters

The output type determines how a model should represent its answer and how its errors should be measured.

### What they mean

- **Regression** predicts a numerical quantity, such as time, temperature, or price.
- **Classification** predicts one or more categories, such as a digit, product type, or whether a message is spam.

### Small example

For an image of a handwritten digit, predicting `7` is classification. Predicting the angle at which the digit was written is regression.

### Common mistakes and limits

- Treating category IDs as quantities. If `cat = 0`, `dog = 1`, and `bird = 2`, the numbers do not mean bird is twice cat.
- Assuming all classification tasks are balanced or equally costly. A rare but important class may need metrics beyond overall accuracy.
- Assuming the task type alone determines the best model; data quality and the use case matter too.

**Takeaway:** Choose the task framing from the meaning of the target, not from how it happens to be stored.

**Self-check:** Is predicting tomorrow's temperature regression or classification?

**Answer:** Regression, because temperature is a numerical quantity.
