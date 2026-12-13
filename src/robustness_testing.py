
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedGroupKFold

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from preprocessing import (
    load_training_data,
    make_preprocessor
)

from hyperparameter_tuning import get_model_configs


BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

RANDOM_STATE = 42

NOISE_FEATURES = [
    "call_failure",
    "seconds_of_use",
    "frequency_of_use",
    "frequency_of_sms",
    "distinct_called_numbers"
]


def add_missing_values(X, rate, rng):

    X_modified = X.copy().astype(float)

    mask = rng.random(X_modified.shape) < rate

    return X_modified.mask(mask)


def add_noise(X, X_train, level, rng):

    X_modified = X.copy().astype(float)

    for column in NOISE_FEATURES:

        std = X_train[column].std(ddof=0)

        noise = rng.normal(
            loc=0,
            scale=level * std,
            size=len(X_modified)
        )

        values = X_modified[column] + noise

        # Keep count-based features nonnegative
        X_modified[column] = (
            values.clip(lower=0).round()
        )

    return X_modified


def get_scores(pipeline, X, score_type):

    if score_type == "decision_function":

        return pipeline.decision_function(X)

    return pipeline.predict_proba(X)[:, 1]


def calculate_metrics(y, scores, threshold,
                      fn_cost, fp_cost):

    predictions = (
        scores >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, predictions, labels=[0, 1]
    ).ravel()

    return {
        "records": len(y),

        "churn_rate": np.mean(y),

        "accuracy": accuracy_score(
            y, predictions
        ),

        "precision": precision_score(
            y, predictions, zero_division=0
        ),

        "recall": recall_score(
            y, predictions, zero_division=0
        ),

        "f1": f1_score(
            y, predictions, zero_division=0
        ),

        "roc_auc": (
            roc_auc_score(y, scores)
            if len(np.unique(y)) == 2
            else np.nan
        ),

        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,

        "cost": fn_cost * fn + fp_cost * fp
    }


def run_robustness_testing():

    RESULTS_DIR.mkdir(exist_ok=True)

    # Load selected model configuration
    with open(
        RESULTS_DIR / "selected_model.json",
        encoding="utf-8"
    ) as file:

        selection = json.load(file)

    model_name = selection["model"]
    threshold = selection["threshold"]
    score_type = selection["score_type"]

    fn_cost = selection["fn_cost"]
    fp_cost = selection["fp_cost"]

    configs = get_model_configs()

    X, y = load_training_data()

    groups = X.groupby(
        X.columns.tolist(),
        sort=False,
        dropna=False
    ).ngroup()

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    all_predictions = []

    print("=" * 65)
    print("TELECOM CHURN - ROBUSTNESS TESTING")
    print("=" * 65)

    print("\nSelected model:", model_name)
    print("Decision threshold:", threshold)
    print("Training records:", len(X))

    splits = cv.split(X, y, groups)

    for fold, (train_idx, val_idx) in enumerate(
        splits, start=1
    ):

        print("\nProcessing fold:", fold)

        assert set(
            groups.iloc[train_idx]
        ).isdisjoint(
            groups.iloc[val_idx]
        )

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        rng = np.random.default_rng(
            RANDOM_STATE + fold
        )

        model, _ = configs[model_name]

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

        pipeline.set_params(
            **selection["parameters"]
        )

        # Train on clean training fold only
        pipeline.fit(X_train, y_train)

        scenarios = {
            "Clean Data": X_val.copy()
        }

        # Missing values experiments
        for rate in [0.05, 0.10, 0.20]:

            name = f"Missing {int(rate * 100)}%"

            scenarios[name] = add_missing_values(
                X_val, rate, rng
            )

        # Noise experiments
        for level in [0.05, 0.10, 0.20]:

            name = f"Noise {int(level * 100)}%"

            scenarios[name] = add_noise(
                X_val, X_train, level, rng
            )

        # Evaluate clean and corrupted copies
        for name, X_modified in scenarios.items():

            scores = get_scores(
                pipeline,
                X_modified,
                score_type
            )

            all_predictions.append(
                pd.DataFrame({
                    "scenario": name,
                    "fold": fold,
                    "row_id": X_val.index,
                    "actual": y_val.to_numpy(),
                    "score": scores
                })
            )

        # Distribution shift simulation
        # Increase representation of low-usage
        # customers using weighted resampling.

        usage_median = X_train[
            "seconds_of_use"
        ].median()

        weights = np.where(
            X_val["seconds_of_use"].to_numpy()
            <= usage_median,
            3.0,
            1.0
        )

        weights = weights / weights.sum()

        sampled_indices = rng.choice(
            len(X_val),
            size=len(X_val),
            replace=True,
            p=weights
        )

        X_shifted = X_val.iloc[sampled_indices]
        y_shifted = y_val.iloc[sampled_indices]

        shifted_scores = get_scores(
            pipeline,
            X_shifted,
            score_type
        )

        all_predictions.append(
            pd.DataFrame({
                "scenario": "Distribution Shift",
                "fold": fold,
                "row_id": X_shifted.index,
                "actual": y_shifted.to_numpy(),
                "score": shifted_scores
            })
        )

    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True
    )

    results = []

    for name, data in predictions_df.groupby(
        "scenario", sort=False
    ):

        result = calculate_metrics(
            data["actual"].to_numpy(),
            data["score"].to_numpy(),
            threshold,
            fn_cost,
            fp_cost
        )

        result["scenario"] = name

        results.append(result)

    results_df = pd.DataFrame(results)

    clean = results_df.loc[
        results_df["scenario"] == "Clean Data"
    ].iloc[0]

    results_df["f1_drop"] = (
        clean["f1"] - results_df["f1"]
    )

    results_df["recall_drop"] = (
        clean["recall"] - results_df["recall"]
    )

    results_df["cost_increase"] = (
        results_df["cost"] - clean["cost"]
    )

    columns = [
        "scenario",
        "records",
        "churn_rate",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "tn",
        "fp",
        "fn",
        "tp",
        "cost",
        "f1_drop",
        "recall_drop",
        "cost_increase"
    ]

    results_df = results_df[columns]

    print("\n" + "=" * 65)
    print("FINAL ROBUSTNESS RESULTS")
    print("=" * 65)

    print(
        results_df.round(4).to_string(
            index=False
        )
    )

    # Identify failure cases
    predictions_df["predicted"] = (
        predictions_df["score"] >= threshold
    ).astype(int)

    failures = predictions_df[
        predictions_df["actual"]
        != predictions_df["predicted"]
    ].copy()

    failures["error_type"] = np.where(
        failures["actual"] == 1,
        "False Negative",
        "False Positive"
    )

    print("\nFailure cases by scenario:")

    print(
        failures.groupby([
            "scenario",
            "error_type"
        ]).size().to_string()
    )

    # Save experiment results
    results_df.to_csv(
        RESULTS_DIR / "robustness_results.csv",
        index=False
    )

    failures.to_csv(
        RESULTS_DIR / "robustness_failure_cases.csv",
        index=False
    )

    # Plot evaluation metrics
    plot_df = results_df.set_index(
        "scenario"
    )

    ax = plot_df[
        ["accuracy", "recall", "f1", "roc_auc"]
    ].plot(
        kind="bar",
        figsize=(13, 7)
    )

    ax.set_title(
        "Model Robustness Under Data Perturbations"
    )

    ax.set_ylabel("Evaluation Score")
    ax.set_xlabel("Scenario")
    ax.set_ylim(0, 1.05)

    plt.xticks(rotation=30, ha="right")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "robustness_comparison.png",
        dpi=200
    )

    plt.close()

    # Plot decision cost
    ax = plot_df["cost"].plot(
        kind="bar",
        figsize=(12, 6)
    )

    ax.set_title("Decision Cost Under Data Changes")
    ax.set_ylabel("Assumed Error Cost")
    ax.set_xlabel("Scenario")

    plt.xticks(rotation=30, ha="right")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "robustness_cost.png",
        dpi=200
    )

    plt.close()

    print("\nResults and failure cases saved.")
    print("Holdout test set was not used.")
    print("ROBUSTNESS TESTING COMPLETED")
    print("=" * 65)


if __name__ == "__main__":

    run_robustness_testing()
