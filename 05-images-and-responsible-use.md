# Images and Responsible Use

This chapter introduces the image concepts used in beginner PyTorch exercises and the limits to keep in view when building models for people.

## 1. Pixels, Channels, and Image Tensors

### Why this matters

A handwritten-digit classifier does not receive a picture as a person sees it. It receives numerical pixel values arranged in a particular shape.

### What the terms mean

A **pixel** is a small picture element with a numerical value. A grayscale image commonly has one **channel**; an RGB image has three channels, one for each color component. A batch of images is often represented as a tensor, with dimensions for batch, channels, height, and width.

Pixel values may be stored in an integer range such as 0 to 255 or transformed to a floating-point range such as 0 to 1. The model's input pipeline must use the expected format.

### Small example

A batch of 16 grayscale images, each 28 by 28 pixels, may have shape `[16, 1, 28, 28]`. An RGB image has three channels, so a batch of 16 images at the same size may have shape `[16, 3, 28, 28]`.

### Common mistakes and limits

- Mixing up image dimension order or omitting the channel dimension.
- Feeding raw integer values when the model expects normalized floating-point values.
- Assuming all images have the same size, color format, or value range.
- Ignoring how resizing, cropping, or compression can affect the task.

**Takeaway:** Confirm image shape, channels, and value range before passing images to a model.

**Self-check:** How many channels does a standard RGB image have?

**Answer:** Three: red, green, and blue.

## 2. Convolutional Neural Networks

### Why this matters

In an image, nearby pixels often form meaningful local patterns such as edges. A fully connected model can ignore this spatial structure, while a convolutional network builds in a way to inspect nearby regions.

### What the terms mean

A **convolutional neural network (CNN)** applies small learned filters across local regions of an image. Applying the same filter at different locations reuses its parameters and can detect a pattern wherever it appears. The resulting grids are called **feature maps**. Later layers combine simpler responses into more complex patterns.

- A **convolution** learns local features.
- An **activation** adds nonlinearity.
- **Pooling** reduces spatial size, often by summarizing small neighborhoods, such as taking their maximum.
- A **classifier** maps extracted features to output scores for classes.

### Small example

A first convolutional layer may learn a filter that responds strongly to a particular edge direction. Later layers can combine edge responses into shapes that help distinguish digits.

### Common mistakes and limits

- Assuming a learned filter has a simple human-interpretable meaning. Some filters are hard to interpret.
- Assuming convolution makes a model invariant to every rotation, scale, or position. It does not; the data and architecture still matter.
- Pooling too aggressively and losing details needed for the task.
- Failing to track how each layer changes the height and width of its input.

**Takeaway:** Convolutions reuse local pattern detectors, making them a natural tool for image data.

**Self-check:** What does a feature map show?

**Answer:** It shows the responses produced by a learned filter at different image locations.

## 3. Batch Normalization

### Why this matters

As a network trains, the distribution of values passed between layers can change. Batch normalization is one technique that can make optimization easier in some settings.

### What it means

**Batch normalization** normalizes activations using statistics computed for a mini-batch during training. It also learns scale and shift values. During evaluation, it normally uses running statistics accumulated during training rather than statistics from the current evaluation batch.

### Small example

A model trained with batch normalization should be switched to evaluation mode before normal inference so the layer uses its stored running statistics and other training-only behavior is disabled.

### Common mistakes and limits

- Forgetting to switch between training and evaluation modes. This also affects dropout.
- Assuming batch normalization always improves accuracy or prevents overfitting.
- Using very small or unrepresentative batches without considering how that affects batch statistics.
- Confusing normalization inside the model with preprocessing that scales raw input data; they are different operations.

**Takeaway:** Batch normalization has different training and evaluation behavior; use the model's modes correctly.

**Self-check:** During normal evaluation, should batch normalization usually compute statistics from the current test batch?

**Answer:** No. It normally uses running statistics accumulated during training.

## 4. Responsible Use and Model Limits

### Why this matters

A model that recognizes images of objects may work poorly for images taken with different cameras or lighting. In higher-impact settings, errors can affect people, so good average performance is not enough.

### What to consider

Models learn from their examples, labels, and data-collection process. Missing groups, historical bias, incorrect labels, or a changed environment can make predictions unreliable. Responsible use includes checking permission and privacy, measuring performance for relevant groups and conditions, communicating uncertainty, and considering human review when mistakes have serious consequences.

### Small example

If a model is trained only on bright, studio-lit product photos but used on dark phone photos, its test score on studio images may not represent its actual performance. Evaluation should include conditions similar to intended use.

### Common mistakes and limits

- Equating a high aggregate score with fairness or suitability for every group.
- Assuming a model remains reliable after data, users, or operating conditions change.
- Using sensitive data without a valid purpose, safeguards, or permission.
- Deploying a high-impact prediction without clear accountability for errors and review.

**Takeaway:** Evaluate a model in the conditions and groups that matter, and match safeguards to the consequences of mistakes.

**Self-check:** Does high accuracy by itself prove a model is appropriate for a high-impact decision?

**Answer:** No. You must also assess error costs, relevant groups, uncertainty, data quality, privacy, and suitable human oversight.
