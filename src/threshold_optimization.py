
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    StratifiedGroupKFold,
    cross_val_predict
)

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

# Project configuration
BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

RANDOM_STATE = 42

FN_COST = 5
FP_COST = 1

CANDIDATES = [
    "KNN",
    "SVM",
    "Random Forest"
]


def evaluate_threshold(y_true, scores, threshold):

    predictions = (
        scores >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "threshold": float(threshold),

        "accuracy": accuracy_score(
            y_true, predictions
        ),

        "precision": precision_score(
            y_true, predictions,
            zero_division=0
        ),

        "recall": recall_score(
            y_true, predictions,
            zero_division=0
        ),

        "f1": f1_score(
            y_true, predictions,
            zero_division=0
        ),

        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),

        "cost": int(
            FN_COST * fn + FP_COST * fp
        )
    }


def optimize_thresholds():

    RESULTS_DIR.mkdir(exist_ok=True)

    X_train, y_train = load_training_data()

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

    for train_idx, val_idx in splits:

        assert set(
            groups.iloc[train_idx]
        ).isdisjoint(
            groups.iloc[val_idx]
        )

    # Load best hyperparameters
    with open(
        RESULTS_DIR / "best_parameters.json",
        encoding="utf-8"
    ) as file:

        best_parameters = json.load(file)

    configs = get_model_configs()

    summary = []
    all_trials = []
    sensitivity_results = []

    print("=" * 65)
    print("TELECOM CHURN - THRESHOLD OPTIMIZATION")
    print("=" * 65)

    print("\nFalse Negative Cost:", FN_COST)
    print("False Positive Cost:", FP_COST)

    print("Training records:", len(X_train))

    for name in CANDIDATES:

        print("\n" + "-" * 65)
        print("MODEL:", name)
        print("-" * 65)

        model, _ = configs[name]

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
            **best_parameters[name]
        )

        # Generate out-of-fold validation scores
        if name == "SVM":

            scores = cross_val_predict(
                pipeline,
                X_train,
                y_train,
                cv=splits,
                method="decision_function",
                n_jobs=2
            )

            default_threshold = 0.0
            score_type = "decision_function"

        else:

            scores = cross_val_predict(
                pipeline,
                X_train,
                y_train,
                cv=splits,
                method="predict_proba",
                n_jobs=2
            )[:, 1]

            default_threshold = 0.5
            score_type = "uncalibrated_probability"

        auc = roc_auc_score(y_train, scores)

        # Test all distinct decision thresholds
        thresholds = np.unique(
            np.append(
                scores,
                [
                    default_threshold,
                    np.nextafter(
                        scores.max(), np.inf
                    )
                ]
            )
        )

        trials = []

        for threshold in thresholds:

            result = evaluate_threshold(
                y_train,
                scores,
                threshold
            )

            result["model"] = name
            trials.append(result)

        trials_df = pd.DataFrame(trials)

        # Select threshold with minimum error cost
        ranked = trials_df.sort_values(
            by=["cost", "f1", "threshold"],
            ascending=[True, False, False]
        )

        best = ranked.iloc[0].to_dict()

        default = evaluate_threshold(
            y_train,
            scores,
            default_threshold
        )

        summary.append({
            "model": name,
            "score_type": score_type,
            "default_threshold": default_threshold,
            "optimized_threshold": best["threshold"],
            "default_cost": default["cost"],
            "optimized_cost": best["cost"],
            "default_f1": default["f1"],
            "optimized_f1": best["f1"],
            "accuracy": best["accuracy"],
            "precision": best["precision"],
            "recall": best["recall"],
            "roc_auc": auc,
            "tn": best["tn"],
            "fp": best["fp"],
            "fn": best["fn"],
            "tp": best["tp"]
        })

        all_trials.append(trials_df)

        # Check sensitivity to assumed error costs
        for fn_cost in [2, 5, 10]:

            sensitivity = trials_df.copy()

            sensitivity["scenario_cost"] = (
                fn_cost * sensitivity["fn"]
                + sensitivity["fp"]
            )

            selected = sensitivity.sort_values(
                by=[
                    "scenario_cost",
                    "f1",
                    "threshold"
                ],
                ascending=[True, False, False]
            ).iloc[0]

            sensitivity_results.append({
                "model": name,
                "fn_cost": fn_cost,
                "fp_cost": 1,
                "threshold": selected["threshold"],
                "cost": selected["scenario_cost"],
                "f1": selected["f1"],
                "recall": selected["recall"]
            })

        print(
            f"Default threshold: "
            f"{default_threshold:.4f}"
        )

        print(
            f"Optimized threshold: "
            f"{best['threshold']:.6f}"
        )

        print(
            "Default cost:",
            default["cost"]
        )

        print(
            "Optimized cost:",
            best["cost"]
        )

        print(
            f"Default F1: "
            f"{default['f1']:.4f}"
        )

        print(
            f"Optimized F1: "
            f"{best['f1']:.4f}"
        )

        print(
            f"Optimized Recall: "
            f"{best['recall']:.4f}"
        )

        print("ROC-AUC:", round(auc, 4))

        print("\nOptimized Confusion Matrix:")

        print(np.array([
            [best["tn"], best["fp"]],
            [best["fn"], best["tp"]]
        ]))

    # Compare candidates by decision cost
    results = pd.DataFrame(summary)

    results = results.sort_values(
        by=["optimized_cost", "optimized_f1"],
        ascending=[True, False]
    )

    results.to_csv(
        RESULTS_DIR / "threshold_results.csv",
        index=False
    )

    pd.concat(
        all_trials,
        ignore_index=True
    ).to_csv(
        RESULTS_DIR / "threshold_trials.csv",
        index=False
    )

    pd.DataFrame(
        sensitivity_results
    ).to_csv(
        RESULTS_DIR / "cost_sensitivity.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("FINAL THRESHOLD COMPARISON")
    print("=" * 65)

    print(
        results.round(4).to_string(index=False)
    )

    best_model = results.iloc[0]

    print(
        "\nBest model by validation cost:",
        best_model["model"]
    )

    print(
        "Selected threshold:",
        best_model["optimized_threshold"]
    )

    print(
        "Minimum validation cost:",
        best_model["optimized_cost"]
    )

    # Save provisional selection
    selection = {
        "model": best_model["model"],
        "threshold": float(
            best_model["optimized_threshold"]
        ),
        "score_type": best_model["score_type"],
        "fn_cost": FN_COST,
        "fp_cost": FP_COST,
        "parameters": best_parameters[
            best_model["model"]
        ]
    }

    with open(
        RESULTS_DIR / "selected_model.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(selection, file, indent=4)

    # Plot decision cost comparison
    plot_df = results.set_index("model")

    ax = plot_df[
        ["default_cost", "optimized_cost"]
    ].plot(
        kind="bar",
        figsize=(10, 6)
    )

    ax.set_title(
        "Decision Cost Before and After Optimization"
    )

    ax.set_ylabel("Assumed Error Cost")
    ax.set_xlabel("Model")

    plt.xticks(rotation=0)

    plt.legend([
        "Default Threshold",
        "Optimized Threshold"
    ])

    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "threshold_comparison.png",
        dpi=200
    )

    plt.close()

    print("\nHoldout test set was not used.")
    print("THRESHOLD OPTIMIZATION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":

    optimize_thresholds()
