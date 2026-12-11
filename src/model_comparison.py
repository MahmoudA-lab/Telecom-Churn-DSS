
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.dummy import DummyClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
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

# Load training data only
X_train, y_train = load_training_data()

# Group identical input records
groups = X_train.groupby(
    X_train.columns.tolist(),
    sort=False,
    dropna=False
).ngroup()

# Create fixed cross-validation folds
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

    train_groups = set(groups.iloc[train_idx])
    val_groups = set(groups.iloc[val_idx])

    assert train_groups.isdisjoint(val_groups)

# Define machine learning models
models = {
    "Baseline": DummyClassifier(
        strategy="most_frequent"
    ),

    "KNN": KNeighborsClassifier(
        n_neighbors=5
    ),

    "Naive Bayes": GaussianNB(),

    "Decision Tree": DecisionTreeClassifier(
        criterion="gini",
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=RANDOM_STATE
    ),

    "SVM": SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale"
    )
}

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

results = []
fold_results = []

print("=" * 65)
print("TELECOM CHURN - MACHINE LEARNING MODEL COMPARISON")
print("=" * 65)

print("\nTraining records:", len(X_train))
print("Input features:", X_train.shape[1])
print("Cross-validation folds:", len(splits))
print("Models:", len(models))

# Train and evaluate every model
for name, model in models.items():

    print("\n" + "-" * 65)
    print("Training model:", name)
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
        "model": name,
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

    results.append(result)

    # Save individual fold results
    for i in range(len(splits)):

        fold_results.append({
            "model": name,
            "fold": i + 1,
            "accuracy": scores["test_accuracy"][i],
            "precision": scores["test_precision"][i],
            "recall": scores["test_recall"][i],
            "f1": scores["test_f1"][i],
            "roc_auc": scores["test_roc_auc"][i],
            "train_f1": scores["train_f1"][i]
        })

    print(f"Accuracy: {result['accuracy']:.4f}")
    print(f"Precision: {result['precision']:.4f}")
    print(f"Recall: {result['recall']:.4f}")
    print(f"F1 Score: {result['f1']:.4f}")
    print(f"ROC-AUC: {result['roc_auc']:.4f}")
    print(f"Training F1: {result['train_f1']:.4f}")
    print(f"F1 Gap: {result['f1_gap']:.4f}")

# Create comparison table
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="f1",
    ascending=False
)

print("\n" + "=" * 65)
print("FINAL CROSS-VALIDATION COMPARISON")
print("=" * 65)

print(
    results_df.round(4).to_string(index=False)
)

best_model = results_df.iloc[0]

print("\nBest initial model:", best_model["model"])
print("Best validation F1:", round(best_model["f1"], 4))

# Save results
RESULTS_DIR.mkdir(exist_ok=True)

results_df.to_csv(
    RESULTS_DIR / "model_comparison.csv",
    index=False
)

pd.DataFrame(fold_results).to_csv(
    RESULTS_DIR / "model_fold_results.csv",
    index=False
)

# Plot model comparison
plot_df = results_df.set_index("model")

ax = plot_df[
    ["accuracy", "precision", "recall", "f1", "roc_auc"]
].plot(
    kind="bar",
    figsize=(13, 7)
)

ax.set_title("Machine Learning Model Comparison")
ax.set_xlabel("Models")
ax.set_ylabel("Cross-Validation Score")
ax.set_ylim(0, 1.05)

plt.xticks(rotation=25, ha="right")
plt.legend(loc="lower right")
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "model_comparison.png",
    dpi=200
)

plt.close()

# Plot training vs validation F1
ax = plot_df[
    ["train_f1", "f1"]
].plot(
    kind="bar",
    figsize=(12, 6)
)

ax.set_title("Training vs Validation F1 Score")
ax.set_xlabel("Models")
ax.set_ylabel("F1 Score")
ax.set_ylim(0, 1.05)

plt.xticks(rotation=25, ha="right")

plt.legend([
    "Training F1",
    "Validation F1"
])

plt.grid(axis="y", alpha=0.25)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "training_vs_validation.png",
    dpi=200
)

plt.close()

print("\nResults and plots saved successfully.")
print("MODEL COMPARISON COMPLETED SUCCESSFULLY")
print("=" * 65)
