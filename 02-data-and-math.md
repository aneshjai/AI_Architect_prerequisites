# Data and Essential Math

This chapter connects the shape of data to the calculations a model performs. The goal is useful intuition, not advanced mathematics.

## 1. Scalars, Vectors, Matrices, and Tensors

### Why this matters

A model may expect a batch of 32 grayscale images, each 28 pixels high and 28 pixels wide. If the input has an unexpected number of dimensions, the model may not know which axis represents examples, channels, height, or width.

### What the terms mean

- A **scalar** is one number, such as `20` minutes.
- A **vector** is an ordered list of numbers, such as `[distance, dispatch_hour]` for one delivery.
- A **matrix** is a two-dimensional grid. A table of deliveries by features is a matrix.
- A **tensor** is a generalization to any number of dimensions. A batch of images is commonly represented as a tensor.
- A tensor's **shape** gives the size of each dimension.

For images in PyTorch, a common shape is `[batch, channels, height, width]`. A grayscale batch of 32 images at 28 by 28 pixels has shape `[32, 1, 28, 28]`.

### Small example

A batch with shape `[32, 1, 28, 28]` contains 32 examples, one channel per example, and 28 rows by 28 columns of pixels. The shape `[32, 3, 224, 224]` commonly represents 32 RGB images at 224 by 224 pixels.

### Common mistakes and limits

- Forgetting that dimension order is a convention, not a universal rule. Check the model or library interface.
- Confusing the number of examples with the number of features.
- Assuming shape tells you everything about data. It does not explain units, meaning, or whether values are valid.

**Takeaway:** Read a tensor's shape as a description of how its values are arranged.

**Self-check:** In `[32, 1, 28, 28]`, how many images are in the batch?

**Answer:** 32. The first dimension is the batch dimension in this convention.

## 2. Weighted Sums and Model Parameters

### Why this matters

A simple delivery estimate can combine distance and a baseline delay. This gives a concrete view of how a model turns features into a prediction.

### What it means

A **weighted sum** multiplies each input by a weight and adds the results. A simple model can be written as:

$$
\hat{y} = wx + b
$$

Here, $x$ is an input feature, $\hat{y}$ is the predicted output, $w$ is a weight, and $b$ is a bias (or intercept). These learned values are parameters. With several features, the model can add one weighted contribution per feature.

A learned weight describes how the prediction changes within this model and data. By itself, it does not prove that the feature causes the outcome.

### Small example

If a toy model is $\hat{y} = 3x + 5$, an input of $x=4$ gives a prediction of 17. Training tries to find parameter values that make predictions useful for the examples and objective.

### Common mistakes and limits

- Reading a weight as proof of cause. Correlation in the data is not causal evidence.
- Interpreting a weight without considering feature units and scaling.
- Assuming a weighted sum can represent every relationship. By itself, it is linear; nonlinear relationships require additional modeling choices.

**Takeaway:** Weights scale feature contributions; bias shifts the prediction.

**Self-check:** In $\hat{y}=3x+5$, what is the prediction when $x=2$?

**Answer:** $3(2)+5=11$.

## 3. Averages, Variation, and Standardization

### Why this matters

Suppose one feature is distance in kilometers, usually between 1 and 20, and another is annual income, between 20,000 and 200,000. Their very different scales can make training harder for some models.

### What the terms mean

The **mean** is the arithmetic average. **Standard deviation** describes how spread out values are around their mean. **Standardization** commonly transforms a value by subtracting the training mean and dividing by the training standard deviation:

$$
z = \frac{x - \mu}{\sigma}
$$

Here, $x$ is the original value, $\mu$ is the mean, and $\sigma$ is the standard deviation. This puts values on a scale centered around zero, measured in standard deviations from the mean.

### Small example

If a training set has mean distance 10 km and standard deviation 2 km, a distance of 14 km standardizes to $(14-10)/2=2$. It is two standard deviations above the training mean.

### Common mistakes and limits

- Calculating the mean and standard deviation from validation or test data. Fit preprocessing statistics on training data only, then reuse them.
- Dividing by zero for a constant feature. Handle features with no variation explicitly.
- Assuming standardization is always necessary or makes every model better. It is useful for many optimization-based models, but the need depends on the model and data.
- Ignoring extreme outliers, which can strongly affect the mean and standard deviation.

**Takeaway:** Fit scaling on training data and apply the same transformation consistently later.

**Self-check:** Should you recompute the mean using each new prediction batch?

**Answer:** No. Reuse the training-set mean and standard deviation so predictions use the same scale as training.

## 4. Functions, Slopes, and Gradients

### Why this matters

If a prediction is too high, training needs to know how changing a parameter could reduce the error. This is the role of gradients in learning.

### What the terms mean

A **function** maps input values to output values. A **slope** describes how much the output changes when an input changes. For functions with many inputs, a **gradient** collects the local rate of change with respect to each input or parameter.

The gradient points toward the direction of greatest local increase in the quantity being differentiated. To reduce a loss, an optimizer generally updates parameters in the opposite direction, scaled by a learning rate.

When calculations are chained through multiple operations, the **chain rule** relates the effect of an earlier value to later results. **Backpropagation** applies this rule through a neural network to calculate gradients efficiently. Automatic differentiation libraries such as PyTorch perform the bookkeeping.

### Small example

For $L(w)=w^2$, the gradient is $2w$. At $w=3$, the gradient is 6, so a small move in the positive direction increases this loss; a gradient-based update moves $w$ in the negative direction.

### Common mistakes and limits

- Treating a gradient as the parameter update itself. The optimizer also considers the learning rate and may use additional state.
- Assuming gradients always point to a global best solution. They describe local change and can be affected by the shape of the loss.
- Confusing backpropagation with the optimizer. Backpropagation calculates gradients; the optimizer uses them to update parameters.
- Assuming a large gradient always means a useful update. Scale, instability, and model context matter.

**Takeaway:** Gradients describe how loss changes; optimizers use them to adjust parameters.

**Self-check:** What does backpropagation calculate, and what does an optimizer do with the result?

**Answer:** Backpropagation calculates parameter gradients. The optimizer uses those gradients to update parameters.
