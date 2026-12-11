
from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "Customer Churn.csv"
SPLIT_PATH = BASE_DIR / "data" / "split_manifest.csv"

# Numerical features
NUMERIC_FEATURES = [
    "call_failure",
    "subscription_length",
    "charge_amount",
    "seconds_of_use",
    "frequency_of_use",
    "frequency_of_sms",
    "distinct_called_numbers",
    "age",
    "customer_value"
]

# Categorical features
CATEGORICAL_FEATURES = [
    "complains",
    "tariff_plan"
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_training_data():

    df = pd.read_csv(DATA_PATH)

    # Normalize column names
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(r"\s+", "_", regex=True)
    )

    manifest = pd.read_csv(SPLIT_PATH)

    # Load training records only
    train_ids = manifest.loc[
        manifest["split"] == "train", "row_id"
    ].tolist()

    train_df = df.iloc[train_ids].copy()

    X_train = train_df[FEATURES]
    y_train = train_df["churn"]

    return X_train, y_train


def make_preprocessor(scale=True):

    # Numerical preprocessing
    numeric_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale:
        numeric_steps.append(
            ("scaler", StandardScaler())
        )

    numeric_pipeline = Pipeline(numeric_steps)

    # Categorical preprocessing
    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ])

    # Combine preprocessing steps
    preprocessor = ColumnTransformer([
        (
            "numeric",
            numeric_pipeline,
            NUMERIC_FEATURES
        ),
        (
            "categorical",
            categorical_pipeline,
            CATEGORICAL_FEATURES
        )
    ])

    return preprocessor


def inspect_outliers(X_train):

    print("\nOUTLIER ANALYSIS - IQR METHOD")

    for column in NUMERIC_FEATURES:

        Q1 = X_train[column].quantile(0.25)
        Q3 = X_train[column].quantile(0.75)

        IQR = Q3 - Q1

        if IQR == 0:
            print(f"{column}: IQR is zero - review manually")
            continue

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        outliers = X_train[
            (X_train[column] < lower_bound)
            |
            (X_train[column] > upper_bound)
        ]

        percentage = (
            len(outliers) / len(X_train)
        ) * 100

        print(
            f"{column}: "
            f"{len(outliers)} potential outliers "
            f"({percentage:.2f}%)"
        )


if __name__ == "__main__":

    print("=" * 60)
    print("TELECOM CHURN - DATA PREPROCESSING")
    print("=" * 60)

    X_train, y_train = load_training_data()

    print("\nTraining input shape:", X_train.shape)
    print("Training target shape:", y_train.shape)

    print("\nMissing values:")
    print(X_train.isnull().sum())

    print("\nNumerical feature summary:")
    print(X_train[NUMERIC_FEATURES].describe().T)

    print("\nCategorical feature distributions:")

    for column in CATEGORICAL_FEATURES:
        print(f"\n{column}:")
        print(X_train[column].value_counts())

    # Inspect potential outliers
    inspect_outliers(X_train)

    # Test preprocessing without scaling
    raw_preprocessor = make_preprocessor(scale=False)

    X_raw = raw_preprocessor.fit_transform(X_train)

    print("\nProcessed shape without scaling:")
    print(X_raw.shape)

    # Test preprocessing with scaling
    scaled_preprocessor = make_preprocessor(scale=True)

    X_scaled = scaled_preprocessor.fit_transform(X_train)

    print("\nProcessed shape with scaling:")
    print(X_scaled.shape)

    print("\nFirst three transformed records:")
    print(X_scaled[:3].round(3))

    print("\nTransformed feature names:")
    print(scaled_preprocessor.get_feature_names_out())

    print("\nPREPROCESSING COMPLETED SUCCESSFULLY")
    print("=" * 60)
