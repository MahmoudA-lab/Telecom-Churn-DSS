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

## Feature Selection Experiment

- Method: SelectKBest with ANOVA F-test.
- Model: KNN with 5 neighbors.
- Validation: 5-fold StratifiedGroupKFold.
- Feature counts tested: 5, 8, 10 and all 13.
- F1 with 5 features: 0.689568.
- F1 with 8 features: 0.724771.
- F1 with 10 features: 0.725673.
- F1 with all features: 0.822004.
- Best accuracy: 0.945549.
- Best ROC-AUC: 0.962266.
- Strongest univariate feature: Customer complaints.
- Conclusion: Removing features reduced KNN performance.
- All 13 transformed features retained for initial model comparison.
- Holdout test data was not used.

## Initial Machine Learning Model Comparison

- Validation: 5-fold StratifiedGroupKFold.
- Six classifiers and one baseline evaluated.
- Baseline accuracy: 0.8433.
- Baseline F1: 0.0000.
- KNN F1: 0.8220.
- Random Forest F1: 0.8057.
- Decision Tree F1: 0.7711.
- SVM F1: 0.5883.
- Logistic Regression F1: 0.5795.
- Naive Bayes F1: 0.4994.
- Best initial model by F1: KNN.
- Best ROC-AUC: Random Forest (0.9785).
- Highest recall: Naive Bayes (0.9188).
- Decision Tree and Random Forest showed substantial
  training-validation performance gaps.
- Further hyperparameter tuning is required.
- Holdout test data was not used.

## Controlled Experiments

### Feature Scaling
- KNN without scaling F1: 0.4620.
- KNN with scaling F1: 0.8220.
- SVM without scaling F1: 0.0000.
- SVM with scaling F1: 0.5883.
- Scaling substantially improved both models.

### KNN Complexity
- K=1 showed overfitting.
- K=3 achieved the highest validation F1: 0.8224.
- K=5 achieved a similar validation F1: 0.8220.
- K=101 and K=201 showed severe underfitting.

### Decision Tree Complexity
- Shallow trees showed underfitting.
- Best tested maximum depth: 12.
- Best validation F1: 0.7852.
- Unlimited depth showed overfitting.
- Unlimited depth training-validation F1 gap: 0.1930.

All experiments used fixed group-aware cross-validation.
Holdout test data was not used.

## Hyperparameter Tuning

- Method: GridSearchCV.
- Cross-validation: 5-fold StratifiedGroupKFold.
- Total parameter combinations: 69.
- Total cross-validation fits: 345.

### Tuned Model Results

- KNN F1: 0.8452.
- SVM F1: 0.8378.
- Random Forest F1: 0.8057.
- Decision Tree F1: 0.7920.
- Logistic Regression F1: 0.6011.
- Naive Bayes F1: 0.4994.

### Best KNN Parameters

- Neighbors: 7.
- Distance: Manhattan.
- Weights: distance.

### Observations

- KNN achieved the highest validation F1.
- SVM achieved the largest improvement after tuning.
- Random Forest achieved the highest ROC-AUC.
- SVM showed a smaller training-validation gap.
- Logistic Regression produced a FutureWarning
  regarding parameter C, but completed successfully.
- Holdout test data was not used.

## Decision Threshold Optimization

- False negative cost: 5 units.
- False positive cost: 1 unit.
- Cost assumptions are hypothetical.
- Optimization used out-of-fold validation predictions.

### Optimized Model Costs

- KNN: 264.
- SVM: 259.
- Random Forest: 250.

### Selected Model

- Model: Random Forest.
- Number of estimators: 100.
- Maximum depth: Unlimited.
- Minimum samples per leaf: 1.
- Decision threshold: 0.23.
- Accuracy: 0.9356.
- Precision: 0.7266.
- Recall: 0.9442.
- F1 Score: 0.8212.
- ROC-AUC: 0.9783.
- True negatives: 1981.
- False positives: 140.
- False negatives: 22.
- True positives: 372.
- Cost before optimization: 511.
- Cost after optimization: 250.
- Cost reduction: 51.08 percent.

The model was selected based on minimum validation
decision cost rather than maximum accuracy alone.

Holdout test data was not used.

## Robustness Testing

- Selected model: Random Forest.
- Fixed decision threshold: 0.23.
- Evaluation: 5-fold group-aware cross-validation.
- Clean data F1: 0.8212.
- Clean data recall: 0.9442.
- Clean data cost: 250.

### Missing Values
- Missing 5% F1: 0.7803.
- Missing 10% F1: 0.7613.
- Missing 20% F1: 0.7088.

### Noise
- Noise 5% F1: 0.7948.
- Noise 10% F1: 0.7619.
- Noise 20% F1: 0.7168.

### Distribution Shift
- F1: 0.8387.
- Recall: 0.9569.
- Churn rate increased from 15.67% to 22.15%.
- Decision cost increased to 301.

### Conclusion
The model showed sensitivity to missing information
and noisy inputs. Distribution changes affected
both evaluation metrics and decision costs.

Clean data results matched threshold optimization.
Holdout test data was not used.

## Final Holdout Evaluation

- Selected model: Random Forest.
- Training records: 2515.
- Unseen testing records: 635.
- Input features: 11.
- Number of trees: 100.
- Decision threshold: 0.23.
- Overlapping feature groups: 0.

### Final Performance

- Accuracy: 0.9543.
- Precision: 0.7812.
- Recall: 0.9901.
- F1 Score: 0.8734.
- ROC-AUC: 0.9894.

### Confusion Matrix

- True negatives: 506.
- False positives: 28.
- False negatives: 1.
- True positives: 100.

### Decision Cost

- Baseline cost: 505.
- Default Random Forest cost: 129.
- Optimized Random Forest cost: 33.
- Cost reduction compared to default: 74.42 percent.

### Model Deployment

- Final model saved to models/final_model.joblib.
- Model serialization test: PASSED.
- Preprocessing pipeline included in the saved artifact.
- No further tuning was performed on holdout data.

## Streamlit Decision Support Application

- Developed a functional five-page Streamlit application.
- Added a custom dark theme and interactive visualizations.
- Integrated the trained Random Forest model.
- Used the fixed decision threshold of 0.23.
- Displayed final holdout evaluation metrics.
- Added manual customer prediction.
- Added customer retention recommendations.
- Added CSV prediction export.
- Added model comparison and scientific experiment pages.
- Added dataset analysis and research limitations.

### Application Testing

- Model loading: PASSED.
- Dashboard: PASSED.
- Low-risk prediction: PASSED (score 0.13).
- High-risk prediction: PASSED (score 0.96).
- CSV export: PASSED.
- Model comparison tabs: PASSED.
- Feature selection display: PASSED.
- Dataset analysis: PASSED.

The churn score is not a calibrated probability.
The application is a research prototype.

## Automated Software Testing

- Testing framework: Python unittest.
- Total automated tests: 9.
- Passed tests: 9.
- Failed tests: 0.
- Execution time: 0.164 seconds.

All automated tests completed successfully.

Verified components:
- Fixed dataset splitting.
- Group separation.
- Data preprocessing.
- Missing value handling.
- KNN from scratch implementation.
- Decision threshold and error cost.
- Trained model loading.
- Low-risk customer prediction.
- High-risk customer prediction.


## Final Repository Reproducibility Audit

- Fresh GitHub clone: PASSED.
- Independent Python virtual environment: PASSED.
- Locked dependency installation: PASSED.
- Final model regeneration: PASSED.
- Automated tests: 9 out of 9 PASSED.
- Test execution time: 0.142 seconds.
- Streamlit application startup: PASSED.
- Dashboard metrics reproduced successfully.

The project was successfully reproduced from a fresh
repository clone on the same Windows machine.

