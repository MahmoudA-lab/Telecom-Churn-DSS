
from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "Customer Churn.csv"

RANDOM_STATE = 42

# Load original dataset
df = pd.read_csv(DATA_PATH)

# Normalize column names
df.columns = (
    df.columns.str.strip()
    .str.lower()
    .str.replace(r"\s+", "_", regex=True)
)

# Separate input features and target
X = df.drop(columns=["churn", "age_group", "status"])
y = df["churn"]

# Group identical input records
groups = X.groupby(
    X.columns.tolist(),
    sort=False,
    dropna=False
).ngroup()

# Create a stratified group split
splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

# Use the first fold as the fixed holdout test set
train_index, test_index = next(
    splitter.split(X, y, groups)
)

# Create training and testing subsets
X_train = X.iloc[train_index]
X_test = X.iloc[test_index]

y_train = y.iloc[train_index]
y_test = y.iloc[test_index]

# Check for overlapping groups
train_groups = set(groups.iloc[train_index])
test_groups = set(groups.iloc[test_index])

overlap = train_groups.intersection(test_groups)

assert len(overlap) == 0
assert len(set(train_index).intersection(test_index)) == 0
assert len(train_index) + len(test_index) == len(df)

# Save fixed split indices
manifest = pd.DataFrame({
    "row_id": df.index,
    "split": "train"
})

manifest.loc[test_index, "split"] = "test"

manifest.to_csv(
    BASE_DIR / "data" / "split_manifest.csv",
    index=False
)

# Display results
print("=" * 60)
print("TELECOM CHURN - DATA SPLITTING")
print("=" * 60)

print("\nTotal records:", len(df))
print("Input features:", X.shape[1])
print("Unique feature groups:", groups.nunique())

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining percentage:",
      round(len(X_train) / len(df) * 100, 2))

print("Testing percentage:",
      round(len(X_test) / len(df) * 100, 2))

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nTraining class percentages:")
print(y_train.value_counts(normalize=True) * 100)

print("\nTesting class distribution:")
print(y_test.value_counts())

print("\nTesting class percentages:")
print(y_test.value_counts(normalize=True) * 100)

print("\nOverlapping feature groups:", len(overlap))

print("\nSplit saved to data/split_manifest.csv")
print("DATA SPLITTING COMPLETED SUCCESSFULLY")

print("=" * 60)
