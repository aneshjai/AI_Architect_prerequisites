# Neural Networks and Training

A neural network is a sequence of calculations whose parameters are adjusted from examples. This chapter follows one prediction from input to update.

## 1. Layers and Activation Functions

### Why this matters

Delivery time may not increase at the same rate for every extra kilometer: city streets and highways can behave differently. A model made only of linear transformations cannot represent a curved relationship, no matter how many such layers are stacked.

### What the terms mean

A **layer** transforms its input values. A **neural network** composes layers so that later calculations can use representations produced by earlier ones. An **activation function** adds nonlinearity between layers, allowing the network to represent more than a single linear transformation.

The **ReLU** activation returns $0$ for negative inputs and returns the input for positive inputs. Other activation functions have different behaviors and uses.

### Small example

For input values `[-2, 0, 3]`, ReLU produces `[0, 0, 3]`. A network can learn combinations of such activations to model more complex patterns.

### Common mistakes and limits

- Stacking only linear layers and expecting a nonlinear model. Their composition is still linear.
- Assuming adding layers always improves performance. Larger networks need suitable data, training, and evaluation.
- Expecting a network to account for information it never receives. A model without a traffic feature cannot directly respond to traffic conditions.

**Takeaway:** Layers combine calculations; nonlinear activations let a network represent richer relationships.

**Self-check:** Why do hidden layers usually use an activation function?

**Answer:** Without nonlinear activations, stacking linear layers is still equivalent to one linear transformation.

## 2. Logits, Probabilities, and Predicted Classes

### Why this matters

A digit classifier must produce an output for each possible digit. It is important to distinguish its raw scores from probability estimates and from the final chosen label.

### What the terms mean

For classification, the final layer often outputs **logits**: raw scores, one per class. Selecting the largest logit gives the predicted class. **Softmax** converts a set of logits into values between zero and one that sum to one, often used as class probabilities for interpretation.

The probabilities are model estimates, not guarantees. During training, a classification loss often expects raw logits so it can apply the appropriate calculation internally.

### Small example

Suppose the logits for classes `cat`, `dog`, and `bird` are `[1.2, 2.4, -0.5]`. The largest score belongs to `dog`, so `dog` is the predicted class. Softmax can express relative scores as probabilities, but those estimates still need evaluation.

### Common mistakes and limits

- Calling logits probabilities. Logits can be any real numbers and do not have to sum to one.
- Applying softmax twice when the loss function already expects logits.
- Treating a high probability as certainty. Models can be confidently wrong or poorly calibrated.

**Takeaway:** Logits are raw class scores; probabilities are transformed scores; a predicted class is a decision based on them.

**Self-check:** Must logits be between zero and one?

**Answer:** No. Logits are unrestricted raw scores; softmax can transform them into values between zero and one that sum to one.

## 3. Loss, Metrics, and the Training Loop

### Why this matters

If the model predicts 30 minutes for a delivery that took 20, training needs a numeric signal for how to adjust the model. People also need understandable measures of whether it is useful.

### What the terms mean

A **loss function** turns predictions and targets into a value used to guide learning. For example, mean squared error averages squared numerical prediction errors. A **metric** summarizes performance in a way that helps evaluate the task, such as mean absolute error or classification accuracy.

A typical training step is:

1. Pass a batch of inputs through the model to get predictions.
2. Compare predictions with targets using a loss.
3. Calculate gradients of the loss with respect to model parameters.
4. Use an optimizer to update parameters.
5. Repeat for more batches and epochs.

A **batch** is a group of examples processed together. An **epoch** is one pass through the training dataset. The **learning rate** controls the scale of optimizer updates.

### Small example

For a true duration of 20 minutes and predicted duration of 30 minutes, the absolute error is 10 minutes and the squared error is 100 minutes squared. Absolute error is easier to interpret in the original unit; squared error penalizes large errors more strongly.

### Common mistakes and limits

- Assuming loss and metric are interchangeable. The training loss guides parameter updates; metrics communicate performance and may not be optimized directly.
- Using a learning rate so large that updates overshoot, or so small that learning is very slow.
- Confusing an epoch with a single parameter update. An epoch typically includes many batches and updates.
- Evaluating on the training data alone and claiming the model will work on new examples.
- Choosing a loss without considering the task or the required target format.

**Takeaway:** Training repeatedly predicts, measures error, calculates gradients, and updates parameters.

**Self-check:** In a standard training step, does the optimizer calculate gradients or use them?

**Answer:** It uses gradients to update parameters; automatic differentiation or backpropagation calculates them.

## 4. Optimizers and Learning Rate

### Why this matters

A useful direction for changing model parameters is not enough: the model also needs a controlled step size. Oversized steps can make training unstable.

### What the terms mean

An **optimizer** is an algorithm that updates parameters using gradients. A **learning rate** is a key setting that controls update size. Common optimizers also keep information from previous updates, but the core idea is that gradients guide parameter changes.

### Small example

For loss $L(w)=w^2$ at $w=3$, the gradient is 6. A simple gradient-descent update with learning rate $0.1$ gives $w_{new}=3-0.1(6)=2.4$. A learning rate of 1 would produce a much larger move and might be unstable in other loss landscapes.

### Common mistakes and limits

- Assuming a higher learning rate always trains faster. It can skip over useful regions or cause loss to diverge.
- Assuming one optimizer or learning rate is best for every task.
- Changing many training settings at once, making it hard to tell which change helped.

**Takeaway:** Gradients indicate a local direction; the optimizer and learning rate determine how parameters move.

**Self-check:** If loss repeatedly jumps up and down or grows, which setting is worth checking first?

**Answer:** Check whether the learning rate is too large, while also checking data, loss, and numerical stability.
