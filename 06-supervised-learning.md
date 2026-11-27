# Supervised Learning: Learning from Known Answers

## Chapter Goals

By the end of this chapter, you should be able to explain what labels provide, distinguish classification from regression, trace a basic supervised-learning workflow, and decide when supervised learning is a reasonable fit.

Companion code: [Training and evaluation examples](examples/01_training_and_evaluation.py).

## 1. The Practical Problem

Imagine a delivery company wants to estimate how many minutes a new delivery will take. It already has records of completed deliveries: distance, dispatch time, weather, and the actual duration. Each record contains the answer the company wants the model to predict.

Or imagine a support team wants to route incoming messages to the right department. Previously handled messages have department labels. In both cases, the model can learn from examples with known answers.

## 2. What Supervised Learning Means

**Supervised learning** trains a model using input examples paired with target answers. The input is often written as $x$ and the target as $y$. The model learns a mapping from inputs to targets:

$$
\hat{y} = f(x)
$$

Here, $f$ is the model and $\hat{y}$ is its prediction. During training, the learning algorithm compares predictions with known targets and adjusts model parameters to reduce a chosen **loss**. The target answers are also called **labels**, especially when they represent categories.

A training record might look like this:

| Distance | Dispatch hour | Actual duration |
| ---: | ---: | ---: |
| 4 km | 11 | 18 minutes |
| 9 km | 17 | 41 minutes |

Distance and dispatch hour are features; actual duration is the target. At prediction time, the actual duration is not known and must not be supplied as an input.

## 3. Two Common Supervised Tasks

### Regression

**Regression** predicts a numerical quantity. Examples include delivery time, energy use, house price, or tomorrow's temperature. Errors have a magnitude: predicting 41 minutes when the answer is 40 is closer than predicting 90 minutes.

Common measures include mean absolute error (average absolute difference, in the target's units) and mean squared error (average squared difference, which gives large errors greater influence). The metric should reflect what mistakes cost in practice.

### Classification

**Classification** predicts a category. Examples include spam/not spam, a product type, or a handwritten digit. A model may output a score for every category, then select one or use a decision threshold.

Accuracy is the share of predictions that are correct, but it can be misleading when categories are imbalanced. For important positive cases, precision and recall may matter more; see [Evaluation and Generalization](04-evaluation-and-generalization.md).

## 4. A Complete Beginner Workflow

1. **Define the decision.** State what must be predicted and when the prediction will be used.
2. **Collect representative labeled examples.** Each example needs inputs that will be available at prediction time and a trustworthy target.
3. **Split data appropriately.** Keep training data for fitting, validation data for development choices, and test data for a final assessment. Group-related or time-ordered records carefully.
4. **Prepare the inputs.** Handle missing or invalid values, encode categories if needed, and scale numeric features when appropriate. Fit preprocessing on training data and reuse it for later data.
5. **Choose a baseline and model.** Begin with a simple method that can be compared with more complex alternatives.
6. **Train.** The learning procedure adjusts parameters to reduce the selected loss on training examples.
7. **Evaluate.** Select settings using validation data; after the approach is chosen, use the test set for a less-biased final estimate.
8. **Inspect errors and use conditions.** Check where it fails, who is affected, and whether future data is likely to differ.

This process is iterative. A weak score may indicate a model issue, but it may also reveal noisy labels, missing features, a flawed target, or a mismatch between the dataset and real use.

## 5. Common Models and When to Use Them

| Model | What it learns | A useful first choice when | Main cautions |
| --- | --- | --- | --- |
| Linear regression | A weighted sum of numeric features for a numeric target | You need a simple regression baseline or a transparent relationship | It represents a linear relationship unless features or transformations add complexity; extreme values can strongly affect squared-error fitting |
| Logistic regression | A weighted sum transformed into class probabilities | You need a fast, interpretable classification baseline, especially for tabular data | Linear decision boundary in the chosen features; probabilities may need calibration |
| Decision tree | A sequence of feature-based splits | Relationships are nonlinear and a small tree's decision path needs inspection | A deep tree can memorize training examples and change substantially with small data changes |
| Random forest | Many trees trained on varied samples/features, with their predictions combined | You want a strong, relatively robust tabular baseline with less tuning than boosting | Harder to interpret as one simple rule; larger models can use more memory |
| Gradient-boosted trees | Trees are added in sequence to improve errors made by the current ensemble | Structured/tabular data has nonlinear patterns and predictive accuracy is important | Requires tuning and careful validation; can overfit noisy data and is less transparent than a small tree |
| Support vector machine (SVM) | A boundary that separates classes with a wide margin; kernels can model some nonlinear boundaries | Text represented by sparse word features or other moderate-sized feature spaces | Scaling matters; kernel choices can be costly; raw scores are not automatically calibrated probabilities |
| k-nearest neighbors (k-NN) | The labels or values of nearby training examples | Similar inputs are expected to have similar outcomes and the dataset is modest | Sensitive to feature scaling and the distance definition; prediction can be slow with many stored examples |
| Neural network | Compositions of learned linear operations and nonlinear activations | Inputs are complex, such as images, audio, or text, or there is enough data for a flexible model | Needs careful training and validation; can require more data, compute, and tuning |

These are starting points, not guarantees. For tabular data, compare a simple linear or logistic baseline with a tree ensemble. For images, a convolutional neural network is a common starting family; for text, a pretrained transformer may be useful when the task and resources justify it. The data, split strategy, error costs, and operational constraints still determine what is appropriate.

### A Little More of the Math

Linear regression often predicts with a weighted sum:

$$
\hat{y} = w^T x + b
$$

Here, $x$ is the feature vector, $w$ contains learned weights, and $b$ is a bias term. A common training objective is mean squared error, which penalizes the average squared difference between $\hat{y}$ and the known target $y$.

For binary classification, logistic regression first computes a score $z = w^T x + b$, then maps it to a probability with the sigmoid function:

$$
p(y=1 \mid x) = \frac{1}{1 + e^{-z}}
$$

Training adjusts $w$ and $b$ to make probabilities agree with labeled examples, commonly using binary cross-entropy loss. For multiple classes, a softmax function can produce a probability for each class. The probability is still an estimate, not a guarantee.

### How to Choose a First Model

1. Establish a simple baseline, such as predicting the training-set average for regression or the most common class for classification.
2. Try a model that matches the data: linear/logistic regression for a compact baseline, tree ensembles for many tabular problems, and neural networks for complex unstructured inputs.
3. Use the same data split and task-relevant metrics for every comparison.
4. Compare not only the score but also error patterns, latency, memory, interpretability, and maintenance cost.

A more complex model is not automatically more useful. A baseline, clean labels, and sound evaluation are often more important than model novelty.

## 6. Where Supervised Learning Fits

It is a strong candidate when:

- The desired output can be defined clearly.
- Enough representative examples can be labeled reliably.
- Inputs needed for prediction will be available at the time of use.
- Mistakes can be measured and compared against a useful baseline.

Typical applications include demand forecasting, quality inspection, document classification, medical image support, fraud-risk scoring, and equipment failure prediction. These examples do not imply that a model should make a high-impact decision on its own; domain review and appropriate safeguards may be necessary.

It may be a poor fit when labels are unavailable or unreliable, the target cannot be measured consistently, the input data will change substantially, or the consequences of errors cannot be responsibly managed.

## 7. Common Mistakes and Limitations

- **Leakage:** including information created after the prediction moment, or allowing held-out data to influence training. The resulting score can look impressive but fail in use.
- **Noisy labels:** inconsistent human judgments teach inconsistent targets. Review label definitions and disagreement.
- **Imbalanced data:** a model can achieve high accuracy by ignoring a rare class. Inspect per-class metrics and error costs.
- **Distribution shift:** future examples may differ from training examples. Past performance is not a permanent guarantee.
- **Correlation mistaken for cause:** predictive features do not necessarily explain why the outcome occurs.
- **Wrong objective:** reducing a mathematical loss does not guarantee that the real-world decision improves.

## 8. Worked Mini-Example

Suppose we want to predict delivery duration. First, define the prediction time as dispatch. Select features known then, such as route distance and dispatch hour. Use historical completed deliveries as labeled examples, with duration as the target. Train a regression model on the training split, compare candidate settings on validation data using an error metric in minutes, and inspect errors by route and time of day. If performance is acceptable, measure once on the held-out test data. Before using the model, confirm that the live system can provide the same feature definitions and that users understand the estimate is uncertain.

Notice what this example does not do: it does not use actual duration as an input, tune against test results, or assume a good average score makes every estimate safe.

## 9. Review

**Takeaway:** Supervised learning learns a prediction from examples paired with known targets. Its quality depends on the target, labels, available inputs, evaluation design, and the real-world cost of errors.

1. **Question:** What distinguishes a feature from a target?
   **Answer:** A feature is an input available to the model; the target is the answer the model is trained to predict.
2. **Question:** Is predicting a house price regression or classification?
   **Answer:** Regression, because the target is a numerical quantity.
3. **Question:** Why should a test set not be used to pick the best learning rate?
   **Answer:** Repeatedly choosing based on test performance makes it part of development and can make the final score overly optimistic. Use validation data for such choices.
4. **Question:** Does a high training score prove the model will work on new cases?
   **Answer:** No. It needs evaluation on appropriately held-out, representative examples.

## Terms to Keep

**Feature:** model input. **Target/label:** desired answer. **Loss:** training objective measuring prediction error. **Classification:** predicting a category. **Regression:** predicting a numerical quantity. **Generalization:** performance on relevant examples not used for fitting.
