
# Telecom Customer Churn Decision Support System

## An-Najah National University
### Data Mining and Machine Learning

## Project Overview

A machine learning decision support system developed to identify customers at risk of leaving a telecommunications company and support cost-sensitive customer retention decisions.

The system compares six machine learning classifiers, investigates model behavior through controlled scientific experiments, and provides an interactive Streamlit application.

## Dataset

Iranian Churn Dataset - UCI Machine Learning Repository.

- Total records: 3150
- Original input features: 13
- Selected input features: 11
- Transformed features: 13
- Training records: 2515
- Holdout testing records: 635
- Non-churn customers: 2655
- Churn customers: 495
- Missing values: 0
- Problem type: Binary Classification

Dataset source:
https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset

Dataset license: CC BY 4.0.

## Machine Learning Models

- Dummy Classifier (Baseline)
- K-Nearest Neighbors
- Gaussian Naive Bayes
- Decision Tree
- Random Forest
- Logistic Regression
- Support Vector Machine

## Methodology

- Exploratory data analysis.
- Group-aware fixed holdout splitting.
- Five-fold StratifiedGroupKFold cross-validation.
- Missing value imputation.
- Categorical feature encoding.
- Numerical feature scaling.
- Feature selection using SelectKBest.
- Hyperparameter optimization using GridSearchCV.
- Cost-sensitive decision threshold optimization.
- Independent holdout evaluation.

Identical input records were grouped to prevent overlap between training and evaluation partitions.

Preprocessing was fitted inside training folds.

## Scientific Experiments

- Feature selection.
- Scaled versus unscaled features.
- Overfitting and underfitting analysis.
- KNN complexity analysis.
- Decision Tree complexity analysis.
- Hyperparameter tuning.
- Decision threshold optimization.
- Cost sensitivity analysis.
- Missing value robustness.
- Noise robustness.
- Simulated distribution shift.

A total of 69 hyperparameter combinations were evaluated using 345 cross-validation fits.

## KNN From Scratch

KNN was implemented from scratch using NumPy and verified against the Scikit-learn implementation.

- Scratch accuracy: 94.55%
- Scratch F1 score: 82.39%
- Prediction agreement: 99.72%
- Unexplained prediction differences: 0

Seven different predictions coincided with possible distance boundary ties.

## Final Selected Model

Random Forest Classifier.

- Number of estimators: 100
- Maximum depth: Unlimited
- Minimum samples per leaf: 1
- Decision threshold: 0.23

The model was selected based on minimum validation decision cost among the three shortlisted classifiers.

Cost = 5 * False Negatives + False Positives

The cost values are hypothetical units.

## Final Holdout Results

| Metric | Result |
|---|---:|
| Accuracy | 95.43% |
| Precision | 78.12% |
| Recall | 99.01% |
| F1 Score | 87.34% |
| ROC-AUC | 98.94% |

### Confusion Matrix

| Actual / Predicted | Not Churn | Churn |
|---|---:|---:|
| Not Churn | 506 | 28 |
| Churn | 1 | 100 |

The model detected 100 out of 101 churn customers in the independent holdout dataset.

## Decision Cost Comparison

| Model | Decision Cost |
|---|---:|
| Baseline | 505 |
| Random Forest - Default | 129 |
| Random Forest - Optimized | 33 |

The optimized decision threshold reduced the assumed error cost by 74.42% compared with the default threshold.

## Streamlit Application

The application contains five pages:

1. Dashboard
2. Customer Prediction
3. Model Comparison
4. Controlled Experiments
5. Dataset Analysis

Application features:

- Interactive visualizations.
- Customer churn prediction.
- Customer retention recommendations.
- CSV prediction export.
- Scientific experiment results.
- Dataset statistics.
- Custom dark theme.

## Technologies

Python, NumPy, Pandas, Scikit-learn, Matplotlib, Streamlit, Joblib and Git.

## Installation

Clone the repository:

```bash
git clone https://github.com/MahmoudA-lab/Telecom-Churn-DSS.git
cd Telecom-Churn-DSS
```

Create and activate a virtual environment on Windows:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install the locked dependencies using a compatible Python version:

```powershell
python -m pip install -r requirements-lock.txt
```

## Generate the Trained Model

The serialized model is excluded from Git.

Recreate the model using the frozen configuration:

```powershell
python src/final_evaluation.py
```

The generated model is saved at:

models/final_model.joblib

## Run the Application

```powershell
python -m streamlit run app/app.py
```

Open http://localhost:8501 in your browser.

## Reproduce All Experiments

```powershell
python src/eda.py
python src/split_data.py
python src/preprocessing.py
python src/feature_selection.py
python src/model_comparison.py
python src/knn_scratch.py
python src/controlled_experiments.py
python src/hyperparameter_tuning.py
python src/threshold_optimization.py
python src/robustness_testing.py
python src/final_evaluation.py
```

Random seed: 42.

Holdout results must not be used for further model tuning.

## Project Structure

- app/ - Streamlit application
- data/ - Dataset and split manifest
- src/ - Machine learning implementations
- results/ - Experimental results and visualizations
- models/ - Generated trained model
- docs/ - Project documentation
- tests/ - Verification tests
- .streamlit/ - Application theme configuration

## Documentation

- DATA_DICTIONARY.md
- EXPERIMENT_LOG.md
- CONTRIBUTIONS.md

## Limitations

- The dataset represents historical Iranian telecom customers.
- Performance on Palestinian telecom customers has not been validated.
- The dataset contains imbalanced target classes.
- Missing information and noisy inputs can reduce model performance.
- Validation results used for model selection may be optimistic.
- Churn scores are not calibrated probabilities.
- Error costs are hypothetical.
- The application is a research prototype, not a production system.

## References

- UCI Machine Learning Repository:
  https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset

- Scikit-learn:
  https://scikit-learn.org/stable/

- NumPy:
  https://numpy.org/doc/

- Streamlit:
  https://docs.streamlit.io/
