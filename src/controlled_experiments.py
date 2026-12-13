
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC

from sklearn.pipeline import Pipeline

from sklearn.model_selection import (
    StratifiedGroupKFold,
    cross_validate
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

# Evaluation metrics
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


def evaluate_model(model, scale=True):

    pipeline = Pipeline([
        (
            "preprocessing",
            make_preprocessor(scale=scale)
        ),
        (
            "classifier",
            model
        )
    ])

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=splits,
        scoring=scoring,
        return_train_score=True,
        error_score="raise"
    )

    result = {
        "accuracy": scores["test_accuracy"].mean(),
        "precision": scores["test_precision"].mean(),
        "recall": scores["test_recall"].mean(),
        "f1": scores["test_f1"].mean(),
        "f1_std": scores["test_f1"].std(),
        "roc_auc": scores["test_roc_auc"].mean(),
        "train_f1": scores["train_f1"].mean()
    }

    result["f1_gap"] = (
        result["train_f1"] - result["f1"]
    )

    return result


# =============================================
# EXPERIMENT 1: RAW VS SCALED FEATURES
# =============================================

def scaling_experiment():

    print("\n" + "=" * 65)
    print("EXPERIMENT 1: SCALING")
    print("=" * 65)

    models = {
        "KNN": KNeighborsClassifier(
            n_neighbors=5
        ),

        "SVM": SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale"
        )
    }

    results = []

    for name, model in models.items():

        for scale in [False, True]:

            result = evaluate_model(
                model,
                scale=scale
            )

            result["model"] = name
            result["scaling"] = scale

            results.append(result)

            print(
                f"{name} | Scaling={scale} | "
                f"Accuracy={result['accuracy']:.4f} | "
                f"F1={result['f1']:.4f} | "
                f"Recall={result['recall']:.4f} | "
                f"AUC={result['roc_auc']:.4f}"
            )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        RESULTS_DIR / "scaling_experiment.csv",
        index=False
    )

    # Plot scaling comparison
    plot_df = results_df.pivot(
        index="model",
        columns="scaling",
        values="f1"
    )

    plot_df = plot_df.rename(
        columns={
            False: "Without Scaling",
            True: "With Scaling"
        }
    )

    ax = plot_df.plot(
        kind="bar",
        figsize=(9, 6)
    )

    ax.set_title("Effect of Feature Scaling")
    ax.set_ylabel("Validation F1 Score")
    ax.set_ylim(0, 1.05)

    plt.xticks(rotation=0)
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "scaling_experiment.png",
        dpi=200
    )

    plt.close()

    return results_df


# =============================================
# EXPERIMENT 2: KNN MODEL COMPLEXITY
# =============================================

def knn_complexity_experiment():

    print("\n" + "=" * 65)
    print("EXPERIMENT 2: KNN COMPLEXITY")
    print("=" * 65)

    k_values = [
        1, 3, 5, 7, 9,
        15, 25, 51, 101, 201
    ]

    results = []

    for k in k_values:

        model = KNeighborsClassifier(
            n_neighbors=k
        )

        result = evaluate_model(
            model,
            scale=True
        )

        result["k"] = k

        results.append(result)

        print(
            f"K={k:3} | "
            f"Train F1={result['train_f1']:.4f} | "
            f"Validation F1={result['f1']:.4f} | "
            f"Gap={result['f1_gap']:.4f}"
        )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        RESULTS_DIR / "knn_complexity.csv",
        index=False
    )

    best = results_df.loc[
        results_df["f1"].idxmax()
    ]

    print("\nBest K:", int(best["k"]))
    print("Best F1:", round(best["f1"], 4))

    plt.figure(figsize=(10, 6))

    plt.plot(
        results_df["k"],
        results_df["train_f1"],
        marker="o",
        label="Training F1"
    )

    plt.plot(
        results_df["k"],
        results_df["f1"],
        marker="s",
        label="Validation F1"
    )

    plt.title("KNN Complexity Analysis")
    plt.xlabel("Number of Neighbors (K)")
    plt.ylabel("F1 Score")

    plt.xscale("log")

    plt.xticks(
        k_values,
        [str(k) for k in k_values]
    )

    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "knn_complexity.png",
        dpi=200
    )

    plt.close()

    return results_df


# =============================================
# EXPERIMENT 3: DECISION TREE COMPLEXITY
# =============================================

def tree_complexity_experiment():

    print("\n" + "=" * 65)
    print("EXPERIMENT 3: DECISION TREE COMPLEXITY")
    print("=" * 65)

    depths = [
        1, 2, 3, 5, 8, 12, 20, None
    ]

    results = []

    for depth in depths:

        model = DecisionTreeClassifier(
            criterion="gini",
            max_depth=depth,
            random_state=RANDOM_STATE
        )

        result = evaluate_model(
            model,
            scale=True
        )

        result["max_depth"] = (
            "Unlimited"
            if depth is None
            else str(depth)
        )

        results.append(result)

        print(
            f"Depth={result['max_depth']:9} | "
            f"Train F1={result['train_f1']:.4f} | "
            f"Validation F1={result['f1']:.4f} | "
            f"Gap={result['f1_gap']:.4f}"
        )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        RESULTS_DIR / "tree_complexity.csv",
        index=False
    )

    best = results_df.loc[
        results_df["f1"].idxmax()
    ]

    print("\nBest Tree Depth:", best["max_depth"])
    print("Best F1:", round(best["f1"], 4))

    plt.figure(figsize=(10, 6))

    plt.plot(
        results_df["max_depth"],
        results_df["train_f1"],
        marker="o",
        label="Training F1"
    )

    plt.plot(
        results_df["max_depth"],
        results_df["f1"],
        marker="s",
        label="Validation F1"
    )

    plt.title("Decision Tree Complexity Analysis")
    plt.xlabel("Maximum Tree Depth")
    plt.ylabel("F1 Score")

    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "tree_complexity.png",
        dpi=200
    )

    plt.close()

    return results_df


# =============================================
# MAIN PROGRAM
# =============================================

if __name__ == "__main__":

    print("=" * 65)
    print("TELECOM CHURN - CONTROLLED EXPERIMENTS")
    print("=" * 65)

    print("\nTraining records:", len(X_train))
    print("Cross-validation folds:", len(splits))

    scaling_experiment()

    knn_complexity_experiment()

    tree_complexity_experiment()

    print("\n" + "=" * 65)
    print("ALL CONTROLLED EXPERIMENTS COMPLETED")
    print("Results and plots saved successfully.")
    print("=" * 65)
