
from pathlib import Path
import pandas as pd

# Dataset path
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "Customer Churn.csv"

# Load dataset
df = pd.read_csv(DATA_PATH)

# Normalize column names
df.columns = (
    df.columns.str.strip()
    .str.lower()
    .str.replace(r"\s+", "_", regex=True)
)

print("=" * 60)
print("TELECOM CUSTOMER CHURN - DATA QUALITY AUDIT")
print("=" * 60)

# 1. Dataset dimensions
print("\n1. Dataset Shape:")
print("Number of records:", df.shape[0])
print("Number of columns:", df.shape[1])

# 2. Column names
print("\n2. Column Names:")
print(df.columns.tolist())

# 3. First five records
print("\n3. First Five Records:")
print(df.head().to_string())

# 4. Data types
print("\n4. Data Types:")
print(df.dtypes)

# 5. Missing values
print("\n5. Missing Values:")
print(df.isnull().sum())
print("Total missing values:", df.isnull().sum().sum())

# 6. Duplicate records
print("\n6. Duplicate Records:")
print("Exact duplicate rows:", df.duplicated().sum())

X = df.drop(columns=["churn"])

print("Repeated feature rows:", X.duplicated().sum())

# 7. Class distribution
print("\n7. Class Distribution:")
print(df["churn"].value_counts())

# 8. Class percentages
print("\n8. Class Percentages:")
print(df["churn"].value_counts(normalize=True) * 100)

# 9. Unique values
print("\n9. Unique Values per Column:")
print(df.nunique())

# 10. Conflicting labels
print("\n10. Identical Inputs with Different Labels:")

feature_columns = X.columns.tolist()

label_counts = df.groupby(
    feature_columns, dropna=False
)["churn"].nunique()

print("Conflicting groups:", (label_counts > 1).sum())

print("\n" + "=" * 60)
print("DATA QUALITY AUDIT COMPLETED")
print("=" * 60)
