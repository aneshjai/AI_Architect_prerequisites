"""Minimal examples of supervised training, metrics, and bias/variance."""

from sklearn.datasets import make_classification, make_friedman1, make_regression
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor


def classification_example():
    """Use validation data to choose a threshold; test once at the end."""
    features, labels = make_classification(
        n_samples=1200,
        n_features=10,
        n_informative=6,
        weights=[0.9, 0.1],
        class_sep=1.5,
        flip_y=0.0,
        random_state=7,
    )
    features_train, features_temp, labels_train, labels_temp = train_test_split(
        features,
        labels,
        test_size=0.4,
        stratify=labels,
        random_state=7,
    )
    features_valid, features_test, labels_valid, labels_test = train_test_split(
        features_temp,
        labels_temp,
        test_size=0.5,
        stratify=labels_temp,
        random_state=7,
    )

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000),
    )
    model.fit(features_train, labels_train)

    # Select a decision threshold on validation data, not on the test set.
    validation_scores = model.predict_proba(features_valid)[:, 1]
    thresholds = [0.2, 0.35, 0.5, 0.65, 0.8]
    threshold, _ = max(
        [
            (
                value,
                f1_score(labels_valid, validation_scores >= value, zero_division=0),
            )
            for value in thresholds
        ],
        key=lambda item: item[1],
    )

    test_scores = model.predict_proba(features_test)[:, 1]
    test_predictions = test_scores >= threshold
    true_negative, false_positive, false_negative, true_positive = confusion_matrix(
        labels_test,
        test_predictions,
        labels=[0, 1],
    ).ravel()

    print("Classification: rare-positive example")
    print(f"Chosen validation threshold: {threshold:.2f}")
    print(f"Confusion matrix counts: TN={true_negative}, FP={false_positive}, "
          f"FN={false_negative}, TP={true_positive}")
    print(f"Accuracy:  {accuracy_score(labels_test, test_predictions):.3f}")
    print(f"Precision: {precision_score(labels_test, test_predictions, zero_division=0):.3f}")
    print(f"Recall:    {recall_score(labels_test, test_predictions, zero_division=0):.3f}")
    print(f"F1:        {f1_score(labels_test, test_predictions, zero_division=0):.3f}")
    print()


def regression_example():
    """Fit a regression model and report errors in useful units."""
    features, targets = make_regression(
        n_samples=800,
        n_features=5,
        noise=15,
        random_state=11,
    )
    features_train, features_test, targets_train, targets_test = train_test_split(
        features,
        targets,
        test_size=0.25,
        random_state=11,
    )

    model = LinearRegression()
    model.fit(features_train, targets_train)
    predictions = model.predict(features_test)
    rmse = mean_squared_error(targets_test, predictions) ** 0.5

    print("Regression")
    print(f"MAE:  {mean_absolute_error(targets_test, predictions):.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R^2:  {r2_score(targets_test, predictions):.3f}")
    print()


def bias_variance_example():
    """Compare training and validation error as tree depth changes."""
    features, targets = make_friedman1(
        n_samples=800,
        n_features=5,
        noise=5,
        random_state=13,
    )
    features_train, features_valid, targets_train, targets_valid = train_test_split(
        features,
        targets,
        test_size=0.3,
        random_state=13,
    )

    print("Decision-tree complexity: training vs validation MSE")
    for depth in (1, 3, None):
        model = DecisionTreeRegressor(max_depth=depth, random_state=13)
        model.fit(features_train, targets_train)
        train_error = mean_squared_error(targets_train, model.predict(features_train))
        valid_error = mean_squared_error(targets_valid, model.predict(features_valid))
        print(f"max_depth={depth}: train={train_error:.2f}, validation={valid_error:.2f}")


if __name__ == "__main__":
    classification_example()
    regression_example()
    bias_variance_example()
