# Unsupervised Learning: Finding Structure Without Supplied Targets

## Chapter Goals

By the end, you should be able to describe what makes a learning task unsupervised, name common task types, interpret a clustering result cautiously, and choose useful checks when there are no known answers.

Companion code: [Unlabeled-learning examples](examples/03_unlabeled_learning.py).

## 1. The Practical Problem

Suppose a service has hundreds of thousands of user records, but no one has assigned users to useful groups. The team would like to explore whether people use the service in distinct ways. There is no column containing the correct segment for each person. Unsupervised methods can help summarize patterns in the available data.

## 2. What Unsupervised Learning Means

**Unsupervised learning** looks for structure in examples without a supplied target for the task. The data may still contain input fields and meaningful information; what is absent is a known answer that says what each example should be predicted as.

The method optimizes a mathematical criterion, such as compact clusters or a low-dimensional representation. That criterion is not automatically the same as a useful business or scientific result. A person must interpret the output and check whether it helps answer the original question.

Unsupervised learning is a broad family, not a guarantee that a model will discover hidden truth. Results depend on the chosen representation, similarity measure, objective, and assumptions.

## 3. Common Unsupervised Tasks

### Clustering

**Clustering** groups examples that are similar under a chosen representation and distance or similarity measure. It is often used for exploration or segmentation.

- **K-means** assigns each example to its nearest center, then recomputes centers until assignments stabilize. Its objective is to reduce the within-cluster squared distance:

   $$
   J = \sum_i \min_k \|x_i - \mu_k\|^2
   $$

   Here $x_i$ is an example and $\mu_k$ is a cluster center. K-means is a useful first choice for numeric, scaled data when compact, roughly round groups are plausible and a number of clusters $k$ can be tried. It can be a poor fit for long irregular shapes, very different cluster densities, or many outliers.
- **Hierarchical clustering** repeatedly joins nearby groups (or splits them) according to a linkage rule. A dendrogram displays the nested merges, which can help explore small or medium datasets where relationships at several group counts matter. Results depend on the distance and linkage rule, and computation can be expensive at large scale.
- **DBSCAN**, a density-based method, groups points with enough neighbors within a radius and marks isolated points as noise. It is useful for irregularly shaped dense groups and outlier discovery when density is fairly consistent. Its radius and minimum-neighbor settings are scale-sensitive, and it can struggle when clusters have very different densities.

No method discovers the one objectively correct number of customer groups. The number and interpretation depend on the question and data.

### Dimensionality Reduction

A dataset may have many columns or a high-dimensional representation. **Dimensionality reduction** summarizes it with fewer values while retaining some chosen structure. **Principal component analysis (PCA)** centers numeric data and finds perpendicular directions, called principal components, that capture as much variance as possible in sequence. Projecting onto the first few components compresses the data; scaling matters when features use different units. The resulting components are combinations of features and may not have simple human meanings.

PCA is useful for compact linear summaries and reducing redundancy in numeric features. For visualizing complex high-dimensional neighborhoods, **t-SNE** and **UMAP** are common nonlinear visualization tools. A two-dimensional visualization is a lossy view; apparent distances between far-apart groups can be misleading and should not be treated as proof of natural categories.

### Anomaly Detection

**Anomaly detection** identifies examples that differ from a learned pattern or from the majority of data. It can be unsupervised when no anomaly labels are available, but anomaly detection can also be supervised when labeled examples exist.

For tabular data, **Isolation Forest** identifies points that are isolated by random feature splits; unusual points tend to be isolated in fewer splits. **Local Outlier Factor (LOF)** compares a point's local density with that of its neighbors. These can prioritize records for human review, such as unusual sensor readings or transactions. Their scores are not automatically probabilities of fraud or failure.

An unusual point is not necessarily an error, fraud, or failure. It is a point to investigate under the domain context. If labeled examples of failures exist, compare with supervised anomaly classification rather than assuming an unsupervised score is best.

### Association and Co-occurrence Patterns

Some methods find items that often occur together, such as products frequently placed in the same basket. These patterns can support exploration, but co-occurrence does not prove that one item causes another or that a recommendation will help a user.

### Matching a Model to the Question

| Goal | Model to try | Use it when | Watch for |
| --- | --- | --- | --- |
| Compact groups in numeric data | K-means | Features can be scaled and roughly compact clusters are plausible | You must choose $k$; outliers and non-round groups can distort centers |
| Explore nested groups | Hierarchical clustering | The dataset is manageable and several levels of grouping are useful | Distance/linkage choices change the tree; large datasets can be costly |
| Irregular dense groups and noise | DBSCAN | Groups are separated by density and density is fairly similar | Radius is scale-sensitive; variable-density groups are difficult |
| Linear compression of numeric features | PCA | You want a compact summary or lower-dimensional inputs | High variance is not necessarily task-relevant information |
| Visualize local neighborhoods | UMAP or t-SNE | You need an exploratory 2D/3D view of complex representations | Plots distort some distances and can vary with settings |
| Rank isolated tabular records | Isolation Forest or LOF | Few or no anomaly labels exist and human review is available | A score is a triage signal, not a confirmed event label |

## 4. A Practical Workflow

1. **Write an exploration question.** For example: “Do usage patterns suggest a small number of distinct ways customers use the service?” Avoid starting with “run clustering” as the goal.
2. **Choose meaningful observations and features.** A cluster is only meaningful relative to the selected representation. Exclude identifiers that merely create arbitrary similarity.
3. **Inspect data quality and scales.** Large-valued columns can dominate distance calculations. Scaling is often important for distance-based methods; use sensible preprocessing and document it.
4. **Choose a method and settings.** Try a simple baseline. Some methods require a number of clusters; others have density or neighborhood settings.
5. **Inspect stability and quality.** Compare results across reasonable settings or samples. Use internal measures such as silhouette scores as clues, not proof of usefulness.
6. **Interpret groups with domain knowledge.** Profile examples and ask whether distinctions are understandable and actionable.
7. **Validate downstream use.** If the result informs a decision, test whether that decision actually improves and monitor for changes.

## 5. Worked Example: Exploring Customer Use

A music service has records of listening frequency, typical session length, and fraction of time spent on playlists. It has no trusted user-category labels. The team can standardize these features, try a clustering method, and inspect whether some groups tend to have short frequent sessions while others have longer sessions.

The output is a hypothesis about patterns in usage, not proof of fixed customer types. The team should check whether clusters are stable, whether they are driven by a single feature, and whether using them helps a specific product question. If clusters change dramatically after a minor setting change, they should not be treated as reliable segments.

## 6. Where It Fits and Where It Does Not

Possible applications include exploratory data analysis, customer or document grouping, data compression, visual summaries, topic exploration, and triage of unusual records.

It is useful when the goal is to explore or summarize structure and task labels are unavailable. It is not a substitute for supervised learning when a clearly defined outcome and reliable labels are available and the actual goal is prediction. It is also a poor choice when a team expects groups to be objectively true without defining what similarity should mean.

## 7. Common Mistakes and Limitations

- **Treating a cluster as a natural fact.** It is a result under chosen features, scaling, distance, and settings.
- **Ignoring feature scales.** A numeric variable with a large range can dominate distances even if it is not more important.
- **Including arbitrary IDs.** User IDs or row numbers can create meaningless separation.
- **Assuming the algorithm knows the right number of groups.** Some methods require that choice; others still depend on settings and assumptions.
- **Using a score as the whole evaluation.** Internal metrics cannot tell you whether the result serves the intended purpose.
- **Calling every rare event an anomaly.** Rare but valid behavior exists, and a common harmful event may not be statistically rare.
- **Reading causal meaning into patterns.** Similarity and co-occurrence are not causal explanations.

## 8. Review

**Takeaway:** Unsupervised learning can organize or summarize data without supplied task labels, but human interpretation and purpose-specific validation remain essential.

1. **Question:** Does an unsupervised cluster tell you the “true” category of each example?
   **Answer:** No. It groups examples under a chosen representation and method; the meaning must be assessed.
2. **Question:** Why scale features before many distance-based clustering methods?
   **Answer:** Features with larger numeric ranges can otherwise dominate the distance calculation.
3. **Question:** Is anomaly detection always unsupervised?
   **Answer:** No. It can use labels when examples of anomalies are available.
4. **Question:** What does a high internal clustering score prove?
   **Answer:** It may indicate structure under that metric, but it does not prove the clusters are meaningful or useful for the real task.

## Terms to Keep

**Cluster:** group formed under a similarity rule. **Dimensionality reduction:** representing data with fewer values. **Anomaly:** example flagged as unusual under a method. **PCA:** linear technique for summarizing numeric variation. **Feature scaling:** changing numeric ranges to make them more comparable.
