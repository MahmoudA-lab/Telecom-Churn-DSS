
from pathlib import Path

import pandas as pd

from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import (
    StratifiedGroupKFold,
    cross_validate
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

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

# Group-aware cross-validation
cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

# Use the same folds for all experiments
splits = list(
    cv.split(X_train, y_train, groups)
)

# Verify that groups do not overlap
for train_idx, val_idx in splits:

    train_groups = set(groups.iloc[train_idx])
    val_groups = set(groups.iloc[val_idx])

    assert train_groups.isdisjoint(val_groups)

# Evaluation metrics
scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc"
}

feature_counts = [5, 8, 10, "all"]

results = []

print("=" * 60)
print("TELECOM CHURN - FEATURE SELECTION")
print("=" * 60)

print("\nTraining records:", len(X_train))
print("Cross-validation folds:", len(splits))

# Compare different feature counts
for k in feature_counts:

    print(f"\nTesting feature count: {k}")

    pipeline = Pipeline([
        (
            "preprocessing",
            make_preprocessor(scale=True)
        ),
        (
            "selection",
            SelectKBest(
                score_func=f_classif,
                k=k
            )
        ),
        (
            "classifier",
            KNeighborsClassifier(n_neighbors=5)
        )
    ])

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=splits,
        scoring=scoring,
        error_score="raise"
    )

    result = {
        "features": k,
        "accuracy": scores["test_accuracy"].mean(),
        "precision": scores["test_precision"].mean(),
        "recall": scores["test_recall"].mean(),
        "f1": scores["test_f1"].mean(),
        "f1_std": scores["test_f1"].std(),
        "roc_auc": scores["test_roc_auc"].mean()
    }

    results.append(result)

    print(f"Accuracy: {result['accuracy']:.4f}")
    print(f"Precision: {result['precision']:.4f}")
    print(f"Recall: {result['recall']:.4f}")
    print(f"F1 Score: {result['f1']:.4f}")
    print(f"ROC-AUC: {result['roc_auc']:.4f}")

# Create results table
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="f1",
    ascending=False
)

print("\nFEATURE SELECTION RESULTS:")
print(results_df.to_string(index=False))

# Identify best feature count for this experiment
best_k = results_df.iloc[0]["features"]

print("\nBest feature count for KNN:", best_k)

# Inspect selected features using training data
preprocessor = make_preprocessor(scale=True)

X_processed = preprocessor.fit_transform(X_train)

feature_names = preprocessor.get_feature_names_out()

selector = SelectKBest(
    score_func=f_classif,
    k=best_k
)

selector.fit(X_processed, y_train)

ranking = pd.DataFrame({
    "feature": feature_names,
    "score": selector.scores_,
    "selected": selector.get_support()
})

ranking = ranking.sort_values(
    by="score",
    ascending=False
)

print("\nFEATURE RANKING:")
print(ranking.to_string(index=False))

# Save experiment results
RESULTS_DIR.mkdir(exist_ok=True)

results_df.to_csv(
    RESULTS_DIR / "feature_selection_results.csv",
    index=False
)

ranking.to_csv(
    RESULTS_DIR / "feature_ranking.csv",
    index=False
)

print("\nResults saved successfully.")
print("FEATURE SELECTION COMPLETED")
print("=" * 60)
