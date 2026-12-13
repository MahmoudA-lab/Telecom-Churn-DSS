
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from sklearn.pipeline import Pipeline

from sklearn.model_selection import (
    StratifiedGroupKFold,
    GridSearchCV
)

from sklearn.metrics import (
    make_scorer,
    precision_score,
    recall_score,
    f1_score
)

from preprocessing import (
    load_training_data,
    make_preprocessor
)

# Project configuration
BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

RANDOM_STATE = 42


def get_model_configs():

    return {
        "KNN": (
            KNeighborsClassifier(),
            {
                "classifier__n_neighbors": [3, 5, 7, 9],
                "classifier__weights": [
                    "uniform", "distance"
                ],
                "classifier__p": [1, 2]
            }
        ),

        "Naive Bayes": (
            GaussianNB(),
            {
                "classifier__var_smoothing": [
                    1e-11, 1e-10, 1e-9,
                    1e-8, 1e-7
                ]
            }
        ),

        "Decision Tree": (
            DecisionTreeClassifier(
                criterion="gini",
                random_state=RANDOM_STATE
            ),
            {
                "classifier__max_depth": [
                    8, 12, 16, None
                ],
                "classifier__min_samples_leaf": [1, 3],
                "classifier__class_weight": [
                    None, "balanced"
                ]
            }
        ),

        "Random Forest": (
            RandomForestClassifier(
                random_state=RANDOM_STATE,
                n_jobs=1
            ),
            {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [
                    8, 12, None
                ],
                "classifier__min_samples_leaf": [1, 3]
            }
        ),

        "Logistic Regression": (
            LogisticRegression(
                max_iter=2000,
                random_state=RANDOM_STATE
            ),
            {
                "classifier__C": [
                    0.01, 0.1, 1, 10
                ],
                "classifier__class_weight": [
                    None, "balanced"
                ]
            }
        ),

        "SVM": (
            SVC(kernel="rbf"),
            {
                "classifier__C": [1, 10, 100],
                "classifier__gamma": [
                    "scale", 0.1
                ],
                "classifier__class_weight": [
                    None, "balanced"
                ]
            }
        )
    }


def run_hyperparameter_tuning():

    RESULTS_DIR.mkdir(exist_ok=True)

    # Load training data only
    X_train, y_train = load_training_data()

    # Group identical input records
    groups = X_train.groupby(
        X_train.columns.tolist(),
        sort=False,
        dropna=False
    ).ngroup()

    # Fixed group-aware cross-validation
    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    splits = list(
        cv.split(X_train, y_train, groups)
    )

    # Verify group separation
    for train_idx, val_idx in splits:

        assert set(
            groups.iloc[train_idx]
        ).isdisjoint(
            groups.iloc[val_idx]
        )

    scoring = {
        "accuracy": "accuracy",

        "precision": make_scorer(
            precision_score,
            zero_division=0
        ),

        "recall": make_scorer(
            recall_score,
            zero_division=0
        ),

        "f1": make_scorer(
            f1_score,
            zero_division=0
        ),

        "roc_auc": "roc_auc"
    }

    results = []
    all_trials = []
    best_parameters = {}

    configs = get_model_configs()

    print("=" * 65)
    print("TELECOM CHURN - HYPERPARAMETER TUNING")
    print("=" * 65)

    print("\nTraining records:", len(X_train))
    print("Cross-validation folds:", len(splits))

    # Tune every classifier
    for name, (model, param_grid) in configs.items():

        print("\n" + "-" * 65)
        print("TUNING MODEL:", name)
        print("-" * 65)

        pipeline = Pipeline([
            (
                "preprocessing",
                make_preprocessor(scale=True)
            ),
            (
                "classifier",
                model
            )
        ])

        search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring=scoring,
            refit="f1",
            cv=splits,
            n_jobs=2,
            return_train_score=True,
            error_score="raise",
            verbose=1
        )

        search.fit(X_train, y_train)

        index = search.best_index_
        cv_results = search.cv_results_

        best_parameters[name] = search.best_params_

        result = {
            "model": name,

            "accuracy":
                cv_results["mean_test_accuracy"][index],

            "precision":
                cv_results["mean_test_precision"][index],

            "recall":
                cv_results["mean_test_recall"][index],

            "f1":
                cv_results["mean_test_f1"][index],

            "f1_std":
                cv_results["std_test_f1"][index],

            "roc_auc":
                cv_results["mean_test_roc_auc"][index],

            "train_f1":
                cv_results["mean_train_f1"][index]
        }

        result["f1_gap"] = (
            result["train_f1"] - result["f1"]
        )

        results.append(result)

        # Save every trial, including weak trials
        trials_df = pd.DataFrame(cv_results)
        trials_df.insert(0, "model", name)

        all_trials.append(trials_df)

        print("\nBest parameters:")
        print(search.best_params_)

        print(f"Accuracy: {result['accuracy']:.4f}")
        print(f"Precision: {result['precision']:.4f}")
        print(f"Recall: {result['recall']:.4f}")
        print(f"F1 Score: {result['f1']:.4f}")
        print(f"ROC-AUC: {result['roc_auc']:.4f}")
        print(f"Training F1: {result['train_f1']:.4f}")
        print(f"F1 Gap: {result['f1_gap']:.4f}")

    # Final tuning results
    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="f1",
        ascending=False
    )

    # Load initial model comparison
    initial_df = pd.read_csv(
        RESULTS_DIR / "model_comparison.csv"
    )

    initial_f1 = initial_df.set_index(
        "model"
    )["f1"]

    results_df["initial_f1"] = (
        results_df["model"].map(initial_f1)
    )

    results_df["f1_improvement"] = (
        results_df["f1"]
        - results_df["initial_f1"]
    )

    print("\n" + "=" * 65)
    print("FINAL HYPERPARAMETER TUNING RESULTS")
    print("=" * 65)

    print(
        results_df.round(4).to_string(index=False)
    )

    best_model = results_df.iloc[0]

    print("\nBest tuned model:", best_model["model"])
    print("Best tuned F1:", round(best_model["f1"], 4))

    # Save best results
    results_df.to_csv(
        RESULTS_DIR / "tuning_results.csv",
        index=False
    )

    # Save all grid search trials
    pd.concat(
        all_trials,
        ignore_index=True
    ).to_csv(
        RESULTS_DIR / "all_tuning_trials.csv",
        index=False
    )

    # Save best model parameters
    def json_converter(value):

        if isinstance(value, np.generic):
            return value.item()

        raise TypeError(
            f"Unsupported type: {type(value)}"
        )

    with open(
        RESULTS_DIR / "best_parameters.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            best_parameters,
            file,
            indent=4,
            default=json_converter
        )

    # Plot before vs after tuning
    plot_df = results_df.set_index("model")

    ax = plot_df[
        ["initial_f1", "f1"]
    ].plot(
        kind="bar",
        figsize=(12, 6)
    )

    ax.set_title(
        "Model Performance Before and After Tuning"
    )

    ax.set_xlabel("Machine Learning Models")
    ax.set_ylabel("Validation F1 Score")
    ax.set_ylim(0, 1.05)

    plt.xticks(rotation=25, ha="right")

    plt.legend([
        "Before Tuning",
        "After Tuning"
    ])

    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "tuning_comparison.png",
        dpi=200
    )

    plt.close()

    print("\nResults and parameters saved successfully.")
    print("HYPERPARAMETER TUNING COMPLETED")
    print("=" * 65)


if __name__ == "__main__":

    run_hyperparameter_tuning()
