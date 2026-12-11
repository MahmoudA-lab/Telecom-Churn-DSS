# Experiment Log

## Initial Dataset Inspection

- Dataset successfully loaded.
- Total records: 3150.
- Total columns: 14.
- Input features: 13.
- Target: Churn.
- Class 0: 2655 records.
- Class 1: 495 records.
- Initial observation: Class imbalance exists.

Further data quality checks are pending.

## Data Quality Audit

- Total records: 3150
- Total columns: 14
- Missing values: 0
- Exact duplicate rows: 300
- Repeated full feature rows: 314
- Conflicting label groups: 14
- Class imbalance identified.

## Fixed Holdout Split

- Method: StratifiedGroupKFold
- Number of folds: 5
- Random state: 42
- Input features: 11
- Unique feature groups: 2826
- Training records: 2515 (79.84%)
- Testing records: 635 (20.16%)
- Training class 0: 2121
- Training class 1: 394
- Testing class 0: 534
- Testing class 1: 101
- Overlapping feature groups: 0

Identical input records are kept within the same split.
The original dataset is preserved.
Age group and status are provisionally excluded.
The test set will remain untouched during model development.

## Data Preprocessing

- Training records: 2515
- Original selected input features: 11
- Numerical features: 9
- Categorical features: 2
- Missing values: 0
- Transformed features: 13
- Numerical imputation: Median
- Categorical imputation: Most frequent
- Categorical encoding: OneHotEncoder
- Feature scaling: StandardScaler
- Outlier detection: IQR method
- Potential outliers retained because they may represent valid customer behavior.
- Preprocessing inspected using training data only.
- Holdout test set remains untouched.
