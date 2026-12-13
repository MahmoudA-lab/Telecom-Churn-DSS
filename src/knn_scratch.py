
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score

from preprocessing import (
    load_training_data,
    make_preprocessor
)

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

RANDOM_STATE = 42


# KNN implementation from scratch
class KNNFromScratch:

    def __init__(self, k=5):

        self.k = k

    def fit(self, X, y):

        self.X_train = np.asarray(X, dtype=float)
        self.y_train = np.asarray(y, dtype=int)

        if not 1 <= self.k <= len(self.X_train):
            raise ValueError("Invalid value of K")

        return self

    def calculate_distances(self, x):

        # Euclidean distance
        distances = np.sqrt(
            np.sum(
                (self.X_train - x) ** 2,
                axis=1
            )
        )

        return distances

    def predict_one(self, x):

        # Calculate distances
        distances = self.calculate_distances(x)

        # Find nearest K neighbors
        nearest_indices = np.argsort(
            distances, kind="stable"
        )[:self.k]

        # Get labels of nearest neighbors
        nearest_labels = self.y_train[
            nearest_indices
        ]

        # Count votes
        votes = np.bincount(
            nearest_labels,
            minlength=2
        )

        # Return majority class
        prediction = np.argmax(votes)

        return prediction

    def predict(self, X):

        X = np.asarray(X, dtype=float)

        predictions = []

        for x in X:

            prediction = self.predict_one(x)

            predictions.append(prediction)

        return np.array(predictions)


def test_small_example():

    X = np.array([
        [0, 0],
        [1, 1],
        [2, 1],
        [8, 8],
        [9, 9],
        [10, 9]
    ])

    y = np.array([0, 0, 0, 1, 1, 1])

    X_new = np.array([
        [1, 2],
        [9, 8]
    ])

    model = KNNFromScratch(k=3)

    model.fit(X, y)

    predictions = model.predict(X_new)

    expected = np.array([0, 1])

    assert np.array_equal(
        predictions, expected
    )

    print("\nSmall manual test:")
    print("Expected:", expected)
    print("Predicted:", predictions)
    print("Small test PASSED")


def compare_with_sklearn():

    X_train, y_train = load_training_data()

    # Group identical input records
    groups = X_train.groupby(
        X_train.columns.tolist(),
        sort=False,
        dropna=False
    ).ngroup()

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    splits = list(
        cv.split(X_train, y_train, groups)
    )

    results = []

    total_correct_matches = 0
    total_predictions = 0
    total_unexplained = 0

    for fold, (train_idx, val_idx) in enumerate(
        splits, start=1
    ):

        print("\n" + "-" * 60)
        print("FOLD:", fold)
        print("-" * 60)

        assert set(
            groups.iloc[train_idx]
        ).isdisjoint(
            groups.iloc[val_idx]
        )

        X_fold_train = X_train.iloc[train_idx]
        X_fold_val = X_train.iloc[val_idx]

        y_fold_train = y_train.iloc[train_idx]
        y_fold_val = y_train.iloc[val_idx]

        # Fit preprocessing on training fold only
        preprocessor = make_preprocessor(
            scale=True
        )

        X_fold_train = preprocessor.fit_transform(
            X_fold_train
        )

        X_fold_val = preprocessor.transform(
            X_fold_val
        )

        # Our KNN implementation
        scratch_model = KNNFromScratch(k=5)

        scratch_model.fit(
            X_fold_train,
            y_fold_train
        )

        scratch_predictions = (
            scratch_model.predict(X_fold_val)
        )

        # Scikit-learn implementation
        sklearn_model = KNeighborsClassifier(
            n_neighbors=5,
            metric="euclidean",
            algorithm="brute"
        )

        sklearn_model.fit(
            X_fold_train,
            y_fold_train
        )

        sklearn_predictions = (
            sklearn_model.predict(X_fold_val)
        )

        # Compare performance
        scratch_accuracy = accuracy_score(
            y_fold_val,
            scratch_predictions
        )

        sklearn_accuracy = accuracy_score(
            y_fold_val,
            sklearn_predictions
        )

        scratch_f1 = f1_score(
            y_fold_val,
            scratch_predictions,
            zero_division=0
        )

        sklearn_f1 = f1_score(
            y_fold_val,
            sklearn_predictions,
            zero_division=0
        )

        # Compare predictions
        matches = np.sum(
            scratch_predictions
            == sklearn_predictions
        )

        agreement = (
            matches / len(y_fold_val)
        ) * 100

        # Investigate different predictions
        mismatch_indices = np.where(
            scratch_predictions
            != sklearn_predictions
        )[0]

        boundary_ties = 0
        unexplained = 0

        for index in mismatch_indices:

            distances = np.sort(
                scratch_model.calculate_distances(
                    X_fold_val[index]
                )
            )

            # Check equal distances at the
            # boundary of the K nearest neighbors
            if np.isclose(
                distances[4],
                distances[5],
                rtol=1e-9,
                atol=1e-12
            ):
                boundary_ties += 1
            else:
                unexplained += 1

        total_correct_matches += int(matches)
        total_predictions += len(y_fold_val)
        total_unexplained += unexplained

        results.append({
            "fold": fold,
            "scratch_accuracy": scratch_accuracy,
            "sklearn_accuracy": sklearn_accuracy,
            "scratch_f1": scratch_f1,
            "sklearn_f1": sklearn_f1,
            "agreement_percent": agreement,
            "different_predictions": len(
                mismatch_indices
            ),
            "boundary_ties": boundary_ties,
            "unexplained_mismatches": unexplained
        })

        print(
            f"Scratch Accuracy: "
            f"{scratch_accuracy:.4f}"
        )

        print(
            f"Sklearn Accuracy: "
            f"{sklearn_accuracy:.4f}"
        )

        print(f"Scratch F1: {scratch_f1:.4f}")
        print(f"Sklearn F1: {sklearn_f1:.4f}")
        print(f"Prediction Agreement: {agreement:.2f}%")

        print(
            "Different predictions:",
            len(mismatch_indices)
        )

        print("Possible boundary ties:", boundary_ties)
        print("Unexplained mismatches:", unexplained)

    results_df = pd.DataFrame(results)

    print("\n" + "=" * 60)
    print("FINAL KNN COMPARISON")
    print("=" * 60)

    print(
        results_df.round(4).to_string(index=False)
    )

    print(
        "\nMean Scratch Accuracy:",
        round(
            results_df["scratch_accuracy"].mean(), 4
        )
    )

    print(
        "Mean Sklearn Accuracy:",
        round(
            results_df["sklearn_accuracy"].mean(), 4
        )
    )

    print(
        "Mean Scratch F1:",
        round(
            results_df["scratch_f1"].mean(), 4
        )
    )

    print(
        "Mean Sklearn F1:",
        round(
            results_df["sklearn_f1"].mean(), 4
        )
    )

    overall_agreement = (
        total_correct_matches
        / total_predictions
    ) * 100

    print(
        f"Overall Prediction Agreement: "
        f"{overall_agreement:.2f}%"
    )

    print(
        "Total unexplained mismatches:",
        total_unexplained
    )

    RESULTS_DIR.mkdir(exist_ok=True)

    results_df.to_csv(
        RESULTS_DIR / "knn_scratch_comparison.csv",
        index=False
    )

    assert total_unexplained == 0, (
        "Unexpected prediction differences found"
    )

    print("\nKNN VERIFICATION COMPLETED")


if __name__ == "__main__":

    print("=" * 60)
    print("KNN FROM SCRATCH - NUMPY IMPLEMENTATION")
    print("=" * 60)

    test_small_example()

    compare_with_sklearn()

    print("=" * 60)

