"""Minimal examples of clustering, semi-supervised, and self-supervised learning."""

import numpy as np
from sklearn.datasets import make_blobs, make_classification
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.semi_supervised import SelfTrainingClassifier


def unsupervised_example():
    """Cluster examples without using known class labels."""
    features, _ = make_blobs(
        n_samples=400,
        centers=3,
        n_features=4,
        cluster_std=1.1,
        random_state=5,
    )
    features = StandardScaler().fit_transform(features)

    clusters = KMeans(n_clusters=3, n_init=10, random_state=5).fit_predict(features)
    reduced = PCA(n_components=2).fit_transform(features)

    print("Unsupervised learning")
    print(f"Silhouette score: {silhouette_score(features, clusters):.3f}")
    print(f"PCA output shape: {reduced.shape}")
    print("The silhouette score summarizes separation; it does not prove the groups are useful.")
    print()


def semi_supervised_example():
    """Compare a labeled-only baseline with self-training on unlabeled examples."""
    features, labels = make_classification(
        n_samples=1000,
        n_features=8,
        n_informative=5,
        n_redundant=0,
        weights=[0.8, 0.2],
        random_state=9,
    )
    features_dev, features_test, labels_dev, labels_test = train_test_split(
        features,
        labels,
        test_size=0.25,
        stratify=labels,
        random_state=9,
    )
    features_labeled, features_unlabeled, labels_labeled, _ = train_test_split(
        features_dev,
        labels_dev,
        test_size=0.8,
        stratify=labels_dev,
        random_state=9,
    )

    # The labeled examples and unlabeled examples are both from the training pool.
    baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    baseline.fit(features_labeled, labels_labeled)

    combined_features = np.vstack((features_labeled, features_unlabeled))
    combined_labels = np.concatenate(
        (labels_labeled, np.full(len(features_unlabeled), -1))
    )
    semi_supervised = SelfTrainingClassifier(
        estimator=make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        threshold=0.8,
        max_iter=10,
    )
    semi_supervised.fit(combined_features, combined_labels)

    pseudo_label_count = int(np.count_nonzero(semi_supervised.transduction_ != -1))
    pseudo_label_count -= len(labels_labeled)

    print("Semi-supervised learning")
    print(f"Labeled training examples: {len(labels_labeled)}")
    print(f"Unlabeled training examples: {len(features_unlabeled)}")
    print(f"Added pseudo-labels: {pseudo_label_count}")
    print(f"Labeled-only test accuracy: {accuracy_score(labels_test, baseline.predict(features_test)):.3f}")
    print(f"Semi-supervised test accuracy: {accuracy_score(labels_test, semi_supervised.predict(features_test)):.3f}")
    print("Compare on the same held-out test set; unlabeled data does not always help.")
    print()


def self_supervised_example():
    """Create a training pair whose target comes from the original text."""
    tokens = "the courier left parcel at the door".split()
    masked_position = 6
    target = tokens[masked_position]
    masked_tokens = tokens.copy()
    masked_tokens[masked_position] = "[MASK]"

    print("Self-supervised learning")
    print(f"Model input: {' '.join(masked_tokens)}")
    print(f"Training target from original text: {target}")
    print("This prepares one example; a transformer would learn from many such pairs.")


if __name__ == "__main__":
    unsupervised_example()
    semi_supervised_example()
    self_supervised_example()
