# Evaluation and Generalization

A model is useful only if it works on the examples and conditions that matter after training. Evaluation is how we estimate that, and careful data handling is essential.

Companion code: [Training and evaluation examples](examples/01_training_and_evaluation.py).

## 1. Training, Validation, and Test Data

### Why this matters

A student who memorizes practice answers may do well on those same exercises but fail a new exam. A model needs one set of examples to learn, a separate set to guide development, and an untouched set for a final check.

### The three roles

| Split | What it is for | What may be learned from it |
| --- | --- | --- |
| **Training** | Fit model parameters and training-only preprocessing | Patterns and parameter values |
| **Validation** | Compare model families, hyperparameters, thresholds, or checkpoints | Development choices, but not final claims |
| **Test** | Estimate performance after choices are finished | Final evaluation only; do not keep tuning against it |

A **parameter** is learned by the model, while a **hyperparameter** is a setting selected during development, such as tree depth or learning rate. If the validation set is repeatedly used to choose settings, its score can become optimistic too. The test set is held back to estimate how the selected process performs on new examples.

### A small split example

Suppose there are 1,200 support messages, each with a category. A first experiment might use 840 for training, 180 for validation, and 180 for testing. These percentages are an example, not a rule: dataset size, class balance, time structure, and the evaluation goal determine the split.

The model fits on training messages. Validation results help select settings. Once the model and procedure are chosen, the test set is used to estimate final performance. With small datasets, **cross-validation** can use several training/validation folds to make model selection less dependent on one split. The test set should still remain separate. For grouped or time-ordered data, use a cross-validation scheme that respects those constraints.

### Match the split to real use

- **Random split:** reasonable when examples are independent and future examples come from a similar population.
- **Stratified split:** keeps approximate class proportions in each split; useful for classification with imbalanced classes.
- **Group split:** keeps related examples, such as photos of the same person, in only one split.
- **Time-based split:** trains on earlier data and evaluates on later data when the task predicts the future.

If photos of the same person appear in both training and test sets, a model may recognize the person's background rather than general object features. If a forecasting model is randomly trained on dates later than its test dates, it can benefit from information that would not be available in real use.

**Takeaway:** Split data to reflect how predictions will be made, and reserve the test set until model choices are complete.

**Self-check:** Which split should guide a choice such as learning rate?

**Answer:** Validation data. The test set is reserved for a final assessment.

## 2. Bias and Variance

### Why this matters

Imagine fitting a straight line to a pattern that clearly bends. The model may be too simple to capture the relationship. Now imagine using a very deep tree that perfectly memorizes a small training set but changes dramatically when a few examples change. These illustrate two different reasons a model may fail to generalize.

### What the terms mean

- **Statistical bias** is systematic error from assumptions that are too restrictive for the underlying pattern. A very simple model may consistently miss important structure.
- **Variance** describes how much the fitted model changes when it is trained on a different sample from the same population. A highly flexible model can be sensitive to small changes in its training data.
- **Irreducible noise** is variation or measurement error that the available inputs cannot predict away.

Under simplifying assumptions, expected squared prediction error can be described as:

$$
	ext{Expected error} \approx \text{bias}^2 + \text{variance} + \text{irreducible noise}
$$

This is a conceptual guide, not an exact formula for every metric or model. Increasing model flexibility can reduce bias but increase variance. The goal is not to minimize one term in isolation; it is to achieve good performance on relevant unseen data.

### Small example

Suppose delivery duration depends on distance in a curved way. A linear model might have high bias because it can only fit a straight-line relationship. A very deep tree might fit every training delivery closely but give unstable predictions for new routes, indicating high variance. A regularized tree or a more suitable smooth model could balance fit and stability.

### A common terminology trap

Statistical bias here means systematic prediction error. It is not the same as **social or sampling bias**, where data collection or decisions unfairly disadvantage a group. Both matter, but they require different checks. A model can have low average statistical error and still perform unfairly across groups.

**Takeaway:** A model can miss patterns because it is too restrictive or fail on new samples because it is too sensitive; measure generalization rather than assuming complexity is always helpful.

**Self-check:** A model performs poorly on both training and validation data. Is high variance the most likely issue?

**Answer:** Usually not. This pattern more often suggests high bias, a poor feature/target setup, or data quality problems. High variance more commonly shows strong training performance and weaker validation performance.

## 3. Data Leakage

### Why this matters

A model predicting whether a patient will return to hospital could appear excellent if one input is a code entered only after the return. The model has indirectly seen the answer.

### What it means

**Data leakage** occurs when information that would not legitimately be available to the model influences training or evaluation. It can enter through features, preprocessing, duplicates, target construction, or repeated use of held-out results.

### Small example

If the dataset is split after computing a global mean for standardization, the validation and test distributions influenced preprocessing. Instead, compute the mean and standard deviation on training data, then apply those same values to other splits.

### Common mistakes and limits

- Using a post-outcome field as an input feature.
- Allowing near-duplicate examples into both training and test sets.
- Fitting preprocessing, feature selection, or imputation on all splits together.
- Believing a high score rules out leakage. Investigate how every feature is created and when it becomes available.

**Takeaway:** Every input and preprocessing step must be valid at the time and place of prediction.

**Self-check:** Should normalization statistics be fit using the test set?

**Answer:** No. Fit them on training data only, then reuse the fitted transformation for validation, test, and future examples.

## 4. Metrics for Classification and Regression

### Why this matters

A fraud detector can be accurate overall by labeling every transaction legitimate when fraud is rare. That score hides the fact that it catches no fraud.

### Start with a confusion matrix

For a binary task, first decide which class is **positive**, such as `fraud`. Compare predictions with known answers:

|  | Predicted positive | Predicted negative |
| --- | ---: | ---: |
| Actually positive | True positive (TP) | False negative (FN) |
| Actually negative | False positive (FP) | True negative (TN) |

This table makes different errors visible. A false negative is a missed positive; a false positive is an unnecessary alert. The more costly error depends on the application.

### Classification metrics

| Metric | Formula | Question it answers |
| --- | --- | --- |
| **Accuracy** | $(TP + TN)/(TP + TN + FP + FN)$ | What fraction of all predictions were correct? |
| **Precision** | $TP/(TP + FP)$ | Of the predicted positives, what fraction were truly positive? |
| **Recall** (sensitivity) | $TP/(TP + FN)$ | Of the actual positives, what fraction did the model find? |
| **Specificity** | $TN/(TN + FP)$ | Of the actual negatives, what fraction did it correctly reject? |
| **F1 score** | $2 \cdot (precision \cdot recall)/(precision + recall)$ | What is the harmonic mean of precision and recall? |

The **F1 score** is high only when both precision and recall are reasonably high. It does not include true negatives, so it is not a universal measure of performance. Some libraries return F1 as 0 when a class has no predicted positives; mathematically, precision is undefined in that case, so check the library's convention.

### Worked imbalanced-class example

Suppose a fraud dataset has 1,000 transactions, 20 of which are fraudulent. A model flags 30 transactions, and 15 of those are fraud. Therefore TP = 15, FP = 15, FN = 5, and TN = 965.

- Accuracy = $(15 + 965)/1000 = 98\%$.
- Precision = $15/(15 + 15) = 50\%$.
- Recall = $15/(15 + 5) = 75\%$.
- Specificity = $965/(965 + 15) \approx 98.5\%$.
- F1 = $2(0.50)(0.75)/(0.50 + 0.75) = 60\%$.

The 98% accuracy sounds strong, but the model misses 5 of the 20 fraud cases. A model that predicts every transaction as legitimate would also be 98% accurate and have zero fraud recall. This is why class balance and error costs matter.

### Thresholds change classification results

Many classifiers first produce a score or estimated probability. A **threshold** converts it into a decision: for a binary task, predict positive if the score exceeds the threshold. Lowering the threshold usually catches more positives (higher recall) but can create more false alarms (lower precision); raising it often has the opposite effect.

The default threshold of 0.5 is not automatically best, especially when errors have unequal costs or probabilities are not calibrated. Choose a threshold using validation data and a stated cost or operating requirement, then evaluate the frozen choice on test data.

For ranking across thresholds, **ROC-AUC** measures how often a randomly selected positive is ranked above a randomly selected negative. **Precision-recall AUC** summarizes the precision-recall trade-off and is often more informative when positives are rare. Neither metric alone chooses an operating threshold or guarantees calibrated probabilities.

For multi-class tasks, **macro averaging** calculates a metric for each class then weights classes equally; **weighted averaging** gives more weight to common classes; **micro averaging** combines counts across classes before calculating the metric. Report the averaging method because the results can differ substantially.

### Regression metrics

For numerical targets, let $y_i$ be the true value and $\hat{y}_i$ the prediction:

| Metric | Formula | Interpretation |
| --- | --- | --- |
| **MAE** | $\frac{1}{n}\sum_i |y_i - \hat{y}_i|$ | Typical absolute error, in the target's units |
| **MSE** | $\frac{1}{n}\sum_i (y_i - \hat{y}_i)^2$ | Squared error; large misses receive much more weight |
| **RMSE** | $\sqrt{MSE}$ | Error in the target's units, still more sensitive to large misses |
| **$R^2$** | $1 - \frac{\sum_i(y_i - \hat{y}_i)^2}{\sum_i(y_i - \bar{y})^2}$ | Improvement over predicting the evaluation-set mean, under this definition |

For actual values `[3, 5]` and predictions `[2, 8]`, the absolute errors are 1 and 3, so MAE is 2. The squared errors are 1 and 9, so MSE is 5 and RMSE is about 2.24. MAE is easier to explain as a typical error; RMSE emphasizes occasional large misses. $R^2$ can be negative on held-out data when the model performs worse than the mean-prediction baseline. It is not a percentage of predictions that are correct.

### Selecting and reporting metrics

Choose a metric from the task and error costs, not from which score looks largest. A medical screening model may prioritize recall, while a limited-capacity review team may need high precision. For delivery-time estimates, MAE in minutes may be directly interpretable, but RMSE may be needed if very late estimates are especially costly. Use a simple baseline and inspect examples as well as aggregate metrics.

**Takeaway:** Accuracy, precision, recall, F1, and regression metrics answer different questions. Pair metrics with a confusion matrix, a baseline, and an understanding of error costs.

**Self-check:** Of actual positive cases, which metric measures the fraction detected?

**Answer:** Recall. Precision instead asks what fraction of predicted positives were truly positive.

## 5. Underfitting, Overfitting, and Regularization

### Why this matters

A model that memorizes training examples may look strong during development but fail on new inputs. A model that is too simple may miss useful patterns even on its training data.

### What the terms mean

- **Underfitting** means a model has not captured enough of the useful pattern; training and validation performance are often both poor.
- **Overfitting** means a model fits training examples much better than it performs on relevant unseen examples.
- **Regularization** refers to methods intended to reduce overfitting or improve generalization. Examples include dropout, weight decay, data augmentation, and early stopping.

**Dropout** randomly sets some activations to zero during training and is disabled during normal evaluation. **Weight decay** modifies optimizer updates to discourage overly large weights. **Data augmentation** applies plausible, label-preserving changes to training examples. **Early stopping** ends training according to a validation-based rule.

### Read Learning Curves

A **learning curve** plots a measure such as loss or error as training proceeds, often once per epoch. Compare training and validation values computed with the same metric:

| Pattern | Possible interpretation | Useful next check |
| --- | --- | --- |
| Training and validation error are both high | Underfitting, weak features, noisy targets, or a pipeline problem | Check labels and features; compare with a simple baseline; consider a more suitable model |
| Training error is low but validation error is much higher | Overfitting, a split mismatch, or distribution differences | Check leakage and split design; consider regularization or more representative data |
| Both are low and reasonably close | The model may generalize well to similar examples | Confirm on untouched test data and inspect important subgroups and error types |
| Validation values fluctuate widely | Small validation set, unstable training, or high variance | Use an appropriate cross-validation strategy or collect more representative data |

These are diagnostic clues, not proofs. A low validation error is only meaningful if the validation set represents intended use and was not repeatedly overused.

### Small example

If training loss continues to improve but validation loss starts getting worse, the model may be overfitting. Early stopping can select an earlier checkpoint based on the validation result.

### Common mistakes and limits

- Treating a widening training/validation gap as conclusive proof. Data quality, split design, and changing conditions can also explain it.
- Assuming more regularization is always better. Excessive regularization can cause underfitting.
- Using the test set to choose when to stop training. Use validation data for development choices.
- Assuming dropout or weight decay repairs biased, mislabeled, or unrepresentative data.

**Takeaway:** Compare training and validation behavior; regularization can help, but it is not a substitute for sound data.

**Self-check:** If both training and validation performance are poor, is overfitting the most likely explanation?

**Answer:** Not usually. That pattern is more consistent with underfitting, though the data, task, and metrics should also be checked.

## 6. Probability and Uncertainty

### Why this matters

A classifier may report 90% confidence in a prediction. A user needs to know whether that number is a reliable confidence estimate or merely a score produced by the model.

### What the terms mean

A **probability** is a value from 0 to 1 that represents a likelihood under a model or statistical description. A model's predicted probability is an estimate, not certainty. A model is **calibrated** when predictions made with a stated confidence level are correct at roughly that rate over comparable cases; for example, among cases assigned about 80%, roughly 80% should be correct.

A **base rate** is how common an outcome is before considering a particular signal. When a positive outcome is rare, many positive predictions can be false alarms even if the model is fairly accurate overall.

### Small example

If 1 in 1,000 people has a condition, a test that is usually correct can still produce more false positives than true positives when applied to a large population. The result depends on the condition's base rate and the test's error rates.

### Common mistakes and limits

- Treating a model probability as a guarantee or as automatically calibrated.
- Ignoring the base rate when interpreting a positive result.
- Assuming calibration in one population transfers unchanged to a different population or time period.
- Showing precise-looking probabilities without validating that the precision is meaningful.

**Takeaway:** Interpret confidence alongside calibration, base rates, and the setting where the model is used.

**Self-check:** Does a predicted probability of 0.9 guarantee that a particular prediction is correct?

**Answer:** No. It is a model estimate; its reliability depends on calibration and whether the case resembles the data on which that reliability was assessed.
