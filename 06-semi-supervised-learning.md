# Semi-Supervised Learning: A Few Labels, More Unlabeled Data

## Chapter Goals

By the end, you should be able to explain why semi-supervised learning uses two kinds of examples, outline a common pseudo-labeling workflow, recognize when its assumptions may fail, and distinguish it from active learning and self-supervised learning.

Companion code: [Unlabeled-learning examples](examples/03_unlabeled_learning.py).

## 1. The Practical Problem

A hospital has many scans but only a small number have been labeled by specialists. Labeling takes time and requires expertise. The hospital would like to use the unlabeled scans too, while still training a model to predict a defined diagnosis category.

This is the motivation for **semi-supervised learning**: combine a relatively small labeled dataset with a larger relevant unlabeled dataset.

## 2. What It Means

In supervised learning, each training example has a target. In unsupervised learning, no task target is supplied. Semi-supervised methods use both:

- A labeled set $L = \{(x_i, y_i)\}$, where each input $x_i$ has a known target $y_i$.
- An unlabeled set $U = \{x_j\}$, with inputs but no known target for the task.

The method still has a defined prediction task, such as classifying scans. Unlabeled examples help only under assumptions about how the data is organized. A common intuition is that nearby or similar examples are likely to share labels, or that examples form regions separated by class boundaries. Those assumptions can be wrong.

## 3. Common Approaches

### Pseudo-Labeling

1. Train a model on the labeled examples.
2. Use it to predict labels for unlabeled training examples.
3. Keep predictions that meet a confidence rule as **pseudo-labels**.
4. Train again using true labels and selected pseudo-labels.
5. Evaluate choices on separate labeled validation data.

A pseudo-label is a model-generated training target, not a verified fact. Errors can reinforce themselves: a wrong confident prediction may teach the next model the same mistake.

A common classification rule accepts a prediction only when its largest class probability exceeds a threshold $\tau$. The threshold controls the trade-off: a high value usually keeps fewer but more confident pseudo-labels; it does not guarantee they are correct. Check class counts so a threshold does not exclude most rare-class examples.

### Consistency-Based Learning

The method creates small, plausible variations of an input and encourages the model to make similar predictions for them. For instance, a slightly cropped image should usually retain its object category. This works only if the transformation preserves the task's meaning; flipping a digit such as `6` may change its label.

In a teacher-student version, a teacher produces a target for a weakly changed input and a student is trained to match it on a more strongly changed view. The consistency objective can be combined with the ordinary labeled-data loss:

$$
L_{total} = L_{labeled} + \lambda L_{unlabeled}
$$

Here $L_{labeled}$ measures error against true labels, $L_{unlabeled}$ measures consistency or pseudo-label error, and $\lambda$ controls the influence of the unlabeled term. If $\lambda$ is too large early on, incorrect unlabeled targets can dominate learning.

### Graph-Based Label Propagation

Some methods connect similar examples in a graph and spread labels through nearby connections. This can be useful when the similarity structure is meaningful, but incorrect connections can also spread incorrect labels.

These are broad intuitions. Specific algorithms make different assumptions and have different implementation details.

### Which Approach to Try

| Method | A reasonable fit | Example model setup | Main risk |
| --- | --- | --- | --- |
| Pseudo-labeling | A classifier learns a useful boundary from a modest labeled set and has many similar unlabeled examples | Train a logistic-regression, tree, or neural classifier, then add selected high-confidence predictions | Confident errors and majority-class bias can compound |
| Consistency / teacher-student | Small, meaning-preserving changes should not change the answer | A neural image classifier learns consistent predictions across image augmentations | Augmentations may alter the class or fail to reflect real variation |
| Graph label propagation | Examples have a meaningful neighborhood structure and a manageable similarity graph | Connect similar documents or images, then propagate seed labels through the graph | Incorrect similarities spread labels across class boundaries |

Start with the simplest supervised baseline. Add a semi-supervised method only if a fixed validation set shows that unlabeled data improves the target task.

## 4. Worked Example: Sorting Support Messages

A team has 300 messages labeled as `billing`, `technical`, or `account access`, plus 20,000 recent unlabeled messages. It first reserves labeled examples for validation and final testing. A model learns from the remaining labeled training messages, then predicts categories for unlabeled training messages. The team adds only selected high-confidence predictions, retrains, and checks whether validation performance improves, especially for each category.

The unlabeled messages should come from the same kind of service and time period as future messages. If a new product release introduces a new category of technical issues, the old model's confident pseudo-labels may be systematically wrong. The team must be able to correct those errors and monitor changing data.

## 5. When It Can Help

Consider it when:

- The task has a clear target and a useful number of trustworthy labels.
- Labels are expensive or slow to obtain.
- A larger pool of unlabeled examples is available and relevant to the same population.
- The labeled examples represent the important categories and operating conditions.
- A clean validation process can reveal whether the unlabeled data actually helps.

Common examples include medical image analysis, document classification, speech recognition, and image labeling, where raw data may be abundant but expert annotation is costly.

## 6. Data Handling and Evaluation

Separate labeled data into training, validation, and test sets before using labels for model development. Use only the permitted training data as the labeled seed set. If an exercise allows unlabeled inputs beyond that set, document the protocol; do not silently use held-out validation or test examples to train. Some research settings explicitly study transductive learning, where the particular unlabeled test inputs are available, but that is a different evaluation setup and should be stated clearly.

Compare the semi-supervised model against a supervised baseline trained on the same labeled training examples. Keep evaluation fixed and inspect performance by class, not only an overall score. A more complex process is justified only if it improves the intended task reliably.

## 7. How It Differs from Nearby Ideas

- **Supervised learning** uses labeled examples only for its task signal.
- **Semi-supervised learning** uses a small labeled set plus unlabeled examples to improve that same task.
- **Self-supervised learning** constructs a prediction target from the input data itself, often at large scale, to learn a reusable representation. It need not start with a small human-labeled set.
- **Active learning** selects which unlabeled examples a person should label next. It is a label-acquisition strategy and can be combined with semi-supervised learning, but it is not the same method.

## 8. Common Mistakes and Limitations

- **Assuming more data always helps.** Unlabeled examples from a different distribution can pull the model in the wrong direction.
- **Trusting pseudo-label confidence blindly.** A model can be confidently wrong, particularly for rare classes.
- **Reinforcing early errors.** Poor pseudo-labels can amplify bias instead of adding useful information.
- **Ignoring class imbalance.** A model may create many pseudo-labels for common classes and few for rare ones.
- **Leaking held-out examples.** Keep validation and test roles clear and follow the stated evaluation protocol.
- **Forgetting label quality.** A large unlabeled pool cannot repair contradictory or incorrect human labels by itself.

## 9. Review

**Takeaway:** Semi-supervised learning uses relevant unlabeled examples alongside a smaller labeled set, but it helps only when its assumptions and data match the task.

1. **Question:** What makes a method semi-supervised?
   **Answer:** It uses both labeled and unlabeled examples for a task with a defined target.
2. **Question:** What is a pseudo-label?
   **Answer:** A target predicted by a model for an unlabeled training example; it is not a verified human label.
3. **Question:** Why compare against a supervised baseline?
   **Answer:** To determine whether the unlabeled data and added complexity actually improve performance.
4. **Question:** Is asking a person to label selected examples the same as semi-supervised learning?
   **Answer:** That is active learning. It can be combined with semi-supervised methods, but it is a separate strategy.
