# Choosing a Learning Approach

This chapter brings the learning paradigms together. Start with the problem and available feedback, not with a favorite algorithm.

## 1. The First Questions

1. **What decision or understanding is needed?** Predict an outcome, explore structure, learn a sequence of actions, or build a reusable representation?
2. **What feedback exists?** Known target answers, unlabeled examples, rewards from actions, or a mixture?
3. **When and where will the model be used?** The available inputs, user groups, operating conditions, and error costs shape the solution.
4. **How will success be checked?** Define a baseline, relevant evaluation data, and measures before trying many methods.
5. **What is the simplest valid approach?** Rules, search, or a standard statistical model may be more appropriate than a complex learning system.

## 2. A Quick Comparison

| Approach | Main training signal | Typical goal | Example | Main caution |
| --- | --- | --- | --- | --- |
| Supervised | Human- or process-provided targets | Predict a known outcome | Classify support requests | Needs reliable, representative labels |
| Unsupervised | Structure or objective derived from unlabeled examples | Explore, group, or summarize | Group usage patterns | Groups depend on representation and settings |
| Semi-supervised | A smaller labeled set plus related unlabeled examples | Improve a defined prediction task | Classify messages with few labeled examples | Unlabeled data can reinforce wrong assumptions |
| Self-supervised | Targets constructed from the input data | Learn a reusable representation | Predict masked words | Pretraining objective may not match the later task |
| Reinforcement | Rewards after actions in an environment | Learn a sequential decision policy | Navigate a simulated robot | Rewards and exploration can be unsafe or misleading |

The table is a guide, not a strict taxonomy. Self-supervised learning is often described as part of unsupervised learning, and practical systems commonly combine approaches.

## 2.1 Model Examples by Data and Goal

The learning paradigm describes the feedback; the **model family** describes the function or procedure used. Several model families can fit the same paradigm. Use this table to choose a starting comparison, not a final answer.

| Data and goal | Reasonable models to compare | Why / when to use | Watch for |
| --- | --- | --- | --- |
| Tabular data, numeric target | Mean baseline, linear regression, random forest, gradient-boosted trees | Linear regression is a simple baseline; tree ensembles capture nonlinear feature interactions with little scaling | Leakage, extrapolation beyond training ranges, and skewed error costs |
| Tabular data, category target | Majority-class baseline, logistic regression, decision tree, random forest, gradient-boosted trees | Logistic regression is a compact probability baseline; ensembles often fit nonlinear boundaries | Class imbalance, calibration, interpretability, and validation strategy |
| Text categorization with limited compute | TF-IDF features plus logistic regression or a linear SVM | Fast, strong baseline for many small or medium text tasks; features are inspectable | Vocabulary drift, preprocessing choices, and limited context handling |
| Text with complex context or many task examples | Fine-tuned pretrained transformer | Uses contextual representations learned during pretraining | Compute and latency cost, domain mismatch, model governance, and overconfidence |
| Image classification | Pretrained convolutional neural network or vision transformer, then fine-tune | Reuses visual features when labels are limited; train from scratch only when data and compute support it | Image leakage across splits, augmentations that change labels, and distribution shift |
| Compact numeric groups | K-means | Efficient when scaled features and roughly compact groups are plausible | Requires trying a cluster count; sensitive to outliers and feature scaling |
| Irregular groups or noise points | DBSCAN | Can find dense shapes and mark isolated observations without setting a group count | Sensitive to radius and struggles with varying densities |
| Sequential discrete control | Tabular Q-learning for tiny states; DQN for larger discrete observations | Value-based learning estimates future reward for each action | Exploration safety, reward design, and interaction cost |
| Continuous control | Policy-gradient or actor-critic methods such as PPO | Learns a stochastic or parameterized policy for continuous actions | Sample cost, tuning, and safe evaluation |

**TF-IDF** represents a document with word weights: frequent words in that document receive more weight, while words common across nearly all documents receive less. A **linear support vector machine (SVM)** learns a separating boundary with a wide margin between classes. These are useful text baselines because text can be represented as many sparse word features. A **transformer** uses attention to relate information across input positions; pretrained transformers can provide contextual text representations. **PPO** means Proximal Policy Optimization, a policy-gradient method commonly used in reinforcement-learning experiments. These model names identify starting points, not guaranteed winners.

Whenever possible, compare against a simpler baseline. A transformer, deep neural network, or reinforcement-learning agent is justified by measured performance and operational fit, not by complexity alone.

## 3. A Decision Guide

- If you have trustworthy examples with the answers you need to predict, begin with **supervised learning**.
- If you have no task labels and want to explore structure, consider **unsupervised learning**.
- If you have some task labels plus a larger, relevant unlabeled training pool, compare **semi-supervised learning** with a supervised baseline.
- If raw data is plentiful and labels are scarce, and a useful target can be created from the data itself, consider **self-supervised pretraining**. Then evaluate adaptation on the actual task.
- If the system must take actions over time and receive rewards based on outcomes, consider **reinforcement learning**, provided a useful reward and safe evaluation environment exist.
- If none of those conditions holds, revisit the problem definition. The task may need better data, a non-learning method, or a different success measure.

## 4. Three Worked Choices

### Predicting delivery duration

Historical deliveries include distance, dispatch hour, and actual duration. The desired output is known for past examples and is numerical. Start with supervised regression. Avoid using any field created after dispatch, compare against a simple baseline, and check error in minutes.

### Exploring unknown customer patterns

A service has usage records but no trusted customer categories. The goal is to discover patterns worth investigating, not to predict an existing label. Try unsupervised summaries or clustering, inspect stability, and ask domain experts whether the patterns answer a real question. Do not treat clusters as fixed customer identities.

### Learning a robot route

A simulated robot repeatedly observes its location, chooses movements, and receives feedback based on reaching a goal safely. Because actions affect future states, reinforcement learning may fit. First ensure that the simulator and reward capture safety as well as speed. If each state already has a known correct action, supervised imitation may be simpler.

## 5. Combining Approaches

A practical project may use more than one paradigm:

- Pretrain a language model with self-supervision, then fine-tune it using supervised labels.
- Use unsupervised clustering to explore a dataset, then ask experts to label selected examples for a supervised model.
- Combine active learning (choosing which examples should be labeled) with semi-supervised learning (using unlabeled examples during training).
- Use supervised perception to recognize an object's state, then a reinforcement-learning policy to choose an action.

Combining methods adds complexity. Keep the evaluation protocol clear so that held-out data does not leak into training or decision-making.

## 6. A Compact Checklist

Before selecting a method, write down:

- The intended prediction or action and its timing.
- The available input data and what is unavailable at that moment.
- The source and quality of labels, rewards, or other training signals.
- A simple baseline and the metric that reflects meaningful errors.
- A data split or test environment that represents intended use.
- Risks from privacy, bias, distribution changes, and incorrect predictions.

## Review

**Takeaway:** Select a learning approach from the problem, feedback, data quality, and risk. The most sophisticated paradigm is not automatically the most appropriate.

1. **Question:** You have many examples and a reliable target for each. What should you try first?
   **Answer:** A supervised baseline.
2. **Question:** Does reinforcement learning fit every task involving a decision?
   **Answer:** No. It is most suitable when actions affect future outcomes and useful reward feedback can be gathered safely. A rule-based, planning, or supervised approach may be simpler.
3. **Question:** Can one project use both self-supervised and supervised learning?
   **Answer:** Yes. Self-supervised pretraining can be followed by supervised fine-tuning.
4. **Question:** What should you do if no available method can be evaluated against the intended use?
   **Answer:** Improve the problem definition, data, or evaluation plan before trusting a model.
