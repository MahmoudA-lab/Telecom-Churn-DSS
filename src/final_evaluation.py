
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

from preprocessing import (
    FEATURES,
    make_preprocessor
)

from hyperparameter_tuning import get_model_configs

from robustness_testing import (
    get_scores,
    calculate_metrics
)


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "Customer Churn.csv"
SPLIT_PATH = BASE_DIR / "data" / "split_manifest.csv"

RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = BASE_DIR / "models"


def load_final_data():

    # Load original dataset
    df = pd.read_csv(DATA_PATH)

    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(r"\s+", "_", regex=True)
    )

    # Load the original fixed split
    manifest = pd.read_csv(SPLIT_PATH)

    assert len(manifest) == len(df)
    assert manifest["row_id"].is_unique

    assert set(manifest["row_id"]) == set(df.index)
    assert set(manifest["split"]) == {"train", "test"}

    train_ids = manifest.loc[
        manifest["split"] == "train",
        "row_id"
    ].tolist()

    test_ids = manifest.loc[
        manifest["split"] == "test",
        "row_id"
    ].tolist()

    assert set(train_ids).isdisjoint(test_ids)

    train_df = df.iloc[train_ids].copy()
    test_df = df.iloc[test_ids].copy()

    X_train = train_df[FEATURES]
    y_train = train_df["churn"]

    X_test = test_df[FEATURES]
    y_test = test_df["churn"]

    # Verify no identical feature groups
    # occur in both training and test sets
    train_groups = set(
        X_train.itertuples(index=False, name=None)
    )

    test_groups = set(
        X_test.itertuples(index=False, name=None)
    )

    assert train_groups.isdisjoint(test_groups)

    return X_train, X_test, y_train, y_test


def run_final_evaluation():

    RESULTS_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)

    # Load selected model and frozen settings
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

    X_train, X_test, y_train, y_test = (
        load_final_data()
    )

    print("=" * 65)
    print("TELECOM CHURN - FINAL MODEL EVALUATION")
    print("=" * 65)

    print("\nSelected model:", model_name)
    print("Decision threshold:", threshold)

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Input features:", len(FEATURES))
    print("Overlapping feature groups: 0")

    print("\nTest class distribution:")
    print(y_test.value_counts())

    # Build the final pipeline
    configs = get_model_configs()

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

    # Train only on the training dataset
    print("\nTraining final model...")

    pipeline.fit(X_train, y_train)

    print("Final model training completed.")

    # Evaluate on unseen holdout test data
    scores = get_scores(
        pipeline,
        X_test,
        score_type
    )

    predictions = (
        scores >= threshold
    ).astype(int)

    default_threshold = (
        0.0
        if score_type == "decision_function"
        else 0.5
    )

    # Compare against the default threshold
    default_metrics = calculate_metrics(
        y_test.to_numpy(),
        scores,
        default_threshold,
        fn_cost,
        fp_cost
    )

    optimized_metrics = calculate_metrics(
        y_test.to_numpy(),
        scores,
        threshold,
        fn_cost,
        fp_cost
    )

    # Baseline predicts class 0 for every customer
    baseline_metrics = calculate_metrics(
        y_test.to_numpy(),
        np.zeros(len(y_test)),
        0.5,
        fn_cost,
        fp_cost
    )

    results = pd.DataFrame([
        {
            "model": "Baseline",
            "threshold": 0.5,
            **baseline_metrics
        },
        {
            "model": model_name + " - Default",
            "threshold": default_threshold,
            **default_metrics
        },
        {
            "model": model_name + " - Optimized",
            "threshold": threshold,
            **optimized_metrics
        }
    ])

    print("\n" + "=" * 65)
    print("FINAL HOLDOUT TEST RESULTS")
    print("=" * 65)

    print(
        results.round(4).to_string(index=False)
    )

    print("\nSELECTED MODEL PERFORMANCE")

    for metric in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc"
    ]:

        print(
            f"{metric.upper()}: "
            f"{optimized_metrics[metric]:.4f}"
        )

    print("\nConfusion Matrix:")

    matrix = np.array([
        [
            optimized_metrics["tn"],
            optimized_metrics["fp"]
        ],
        [
            optimized_metrics["fn"],
            optimized_metrics["tp"]
        ]
    ])

    print(matrix)

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=[
                "Not Churn",
                "Churn"
            ],
            zero_division=0
        )
    )

    print(
        "Default decision cost:",
        default_metrics["cost"]
    )

    print(
        "Optimized decision cost:",
        optimized_metrics["cost"]
    )

    # Save metrics
    results.to_csv(
        RESULTS_DIR / "final_test_results.csv",
        index=False
    )

    # Save individual predictions
    prediction_df = X_test.copy()

    prediction_df.insert(
        0, "row_id", X_test.index
    )

    prediction_df["actual"] = (
        y_test.to_numpy()
    )

    prediction_df["predicted"] = predictions
    prediction_df["churn_score"] = scores

    prediction_df["correct"] = (
        prediction_df["actual"]
        == prediction_df["predicted"]
    )

    prediction_df.to_csv(
        RESULTS_DIR / "final_predictions.csv",
        index=False
    )

    # Save failure cases
    failures = prediction_df.loc[
        ~prediction_df["correct"]
    ].copy()

    failures["error_type"] = np.where(
        failures["actual"] == 1,
        "False Negative",
        "False Positive"
    )

    failures.to_csv(
        RESULTS_DIR / "final_failure_cases.csv",
        index=False
    )

    print("\nTotal incorrect predictions:", len(failures))

    print("\nFailure types:")
    print(failures["error_type"].value_counts())

    # Confusion matrix plot
    fig, ax = plt.subplots(figsize=(7, 6))

    ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=[
            "Not Churn",
            "Churn"
        ]
    ).plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(
        "Final Holdout Test Confusion Matrix"
    )

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "final_confusion_matrix.png",
        dpi=200
    )

    plt.close()

    # ROC curve
    fig, ax = plt.subplots(figsize=(8, 6))

    RocCurveDisplay.from_predictions(
        y_test,
        scores,
        name=model_name,
        ax=ax
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    ax.set_title(
        "Final Holdout Test ROC Curve"
    )

    ax.legend()
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "final_roc_curve.png",
        dpi=200
    )

    plt.close()

    # Compare final results
    ax = results.set_index("model")[
        [
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc"
        ]
    ].plot(
        kind="bar",
        figsize=(12, 7)
    )

    ax.set_title("Final Test Performance")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)

    plt.xticks(rotation=15, ha="right")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "final_model_comparison.png",
        dpi=200
    )

    plt.close()

    # Save complete trained model
    artifact = {
        "pipeline": pipeline,
        "model_name": model_name,
        "features": FEATURES,
        "threshold": threshold,
        "score_type": score_type,
        "fn_cost": fn_cost,
        "fp_cost": fp_cost,
        "parameters": selection["parameters"]
    }

    model_path = MODELS_DIR / "final_model.joblib"

    joblib.dump(
        artifact,
        model_path
    )

    # Verify saved model can be loaded
    loaded_artifact = joblib.load(model_path)

    reloaded_scores = get_scores(
        loaded_artifact["pipeline"],
        X_test,
        loaded_artifact["score_type"]
    )

    assert np.allclose(
        scores,
        reloaded_scores
    )

    assert np.array_equal(
        predictions,
        (
            reloaded_scores
            >= loaded_artifact["threshold"]
        ).astype(int)
    )

    print("\nModel serialization test: PASSED")

    print(
        "Model saved to:",
        model_path
    )

    print("\nAll final results saved successfully.")
    print("FINAL MODEL EVALUATION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":

    run_final_evaluation()

