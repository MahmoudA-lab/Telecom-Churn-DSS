from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.metrics import roc_curve

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
DATA_PATH = BASE_DIR / "data" / "Customer Churn.csv"
SPLIT_PATH = BASE_DIR / "data" / "split_manifest.csv"
MODEL_PATH = BASE_DIR / "models" / "final_model.joblib"

st.set_page_config(page_title="Telecom Intelligence", page_icon="📡", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1440px; padding-top: 2.2rem; padding-bottom: 3rem;}
[data-testid="stSidebar"] {border-right: 1px solid #263850;}
[data-testid="stMetric"] {background: #142238; border: 1px solid #263850;
    border-radius: 14px; padding: 16px 18px; min-height: 112px;}
[data-testid="stMetricValue"] {color: #7DD3FC;}
.hero {padding: 26px 30px; border-radius: 18px; margin-bottom: 24px;
    background: linear-gradient(115deg,#142238,#153654); border: 1px solid #294B67;}
.hero .eyebrow {font-size: .78rem; font-weight: 700; letter-spacing: .14em; color: #7DD3FC;}
.hero h1 {font-size: clamp(1.65rem,3vw,2.4rem); color: #F1F5F9; margin: 9px 0; padding: 0;}
.hero p {color: #C1D5E7; margin: 0; font-size: 1rem;}
[data-testid="stForm"] {border: 1px solid #263850; border-radius: 14px; padding: 1.2rem;}
</style>
""", unsafe_allow_html=True)


def hero(label, title, description):
    # Only static, developer-authored text is passed here.
    st.markdown(f'''<div class="hero"><div class="eyebrow">{label}</div>
    <h1>{title}</h1><p>{description}</p></div>''', unsafe_allow_html=True)


@st.cache_resource
def load_model(path, modified):
    return joblib.load(path)


@st.cache_data
def read_csv(path, modified):
    return pd.read_csv(path)


def read_table(path):
    return read_csv(str(path), path.stat().st_mtime_ns)


def results(filename):
    path = RESULTS_DIR / filename
    if not path.exists():
        st.warning(f"Missing results file: {filename}")
        return pd.DataFrame()
    return read_table(path)


def show_plot(filename):
    path = RESULTS_DIR / filename
    if path.exists():
        st.image(str(path))
    else:
        st.warning(f"Missing image: {filename}")


def table(df):
    if not df.empty:
        st.dataframe(df.round(4), hide_index=True)


def scores_for(frame):
    if artifact["score_type"] == "decision_function":
        return pipeline.decision_function(frame)
    return pipeline.predict_proba(frame)[:, 1]


if not MODEL_PATH.exists():
    st.error("Trained model is missing. Run the following command from the project root.")
    st.code("python src/final_evaluation.py", language="powershell")
    st.stop()

artifact = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
pipeline = artifact["pipeline"]
features = list(artifact["features"])
threshold = float(artifact["threshold"])
model_name = artifact["model_name"]

st.sidebar.title("📡 Telecom Intelligence")
st.sidebar.caption("CUSTOMER RETENTION / ML DSS")
page = st.sidebar.radio("Navigation", ["Dashboard", "Customer Prediction",
    "Model Comparison", "Experiments", "Dataset Analysis"])
st.sidebar.divider()
st.sidebar.success("Model loaded")
st.sidebar.write(f"**Model:** {model_name}")
st.sidebar.write(f"**Threshold:** {threshold:.2f}")
st.sidebar.caption("An-Najah National University · Data Mining & Machine Learning")
st.sidebar.caption("Research prototype · Not a production system")


def load_dataset():
    df = read_table(DATA_PATH)
    df.columns = df.columns.str.strip().str.lower().str.replace(r"\s+", "_", regex=True)
    return df


def load_training():
    df = load_dataset()
    manifest = read_table(SPLIT_PATH)
    ids = manifest.loc[manifest["split"] == "train", "row_id"].tolist()
    return df.iloc[ids].copy()


if page == "Dashboard":
    hero("01 / PERFORMANCE OVERVIEW", "Customer Retention Intelligence",
         "Cost-sensitive churn prediction · Independent holdout evaluation")
    final = results("final_test_results.csv")
    if not final.empty:
        selected = final.loc[final["model"].str.endswith(" - Optimized")].iloc[0]
        default = final.loc[final["model"].str.endswith(" - Default")].iloc[0]
        baseline = final.loc[final["model"] == "Baseline"].iloc[0]
        cols = st.columns(5)
        for col, label, key in zip(cols, ["Accuracy", "Recall", "Precision", "F1 score", "ROC-AUC"],
                                   ["accuracy", "recall", "precision", "f1", "roc_auc"]):
            col.metric(label, f"{selected[key]:.2%}")
        st.caption("All five metrics are from the fixed holdout test set, not cross-validation.")
        st.subheader("Retention impact")
        a, b, c, d = st.columns(4)
        a.metric("Test customers", int(selected["records"]))
        b.metric("Churn detected", f"{int(selected['tp'])}/{int(selected['tp'] + selected['fn'])}")
        c.metric("Missed churn", int(selected["fn"]))
        reduction = 1 - selected["cost"] / default["cost"] if default["cost"] else 0
        d.metric("Cost reduction vs default", f"{reduction:.2%}")
        left, right = st.columns(2)
        with left:
            st.subheader("Decision cost")
            cost = pd.DataFrame({"Scenario": ["1 · Baseline", "2 · Default", "3 · Optimized"],
                                 "Cost units": [baseline["cost"], default["cost"], selected["cost"]]})
            st.bar_chart(cost.set_index("Scenario"))
            st.caption(f"Hypothetical units: FN × {artifact['fn_cost']} + FP × {artifact['fp_cost']}.")
        with right:
            st.subheader("ROC curve")
            pred = results("final_predictions.csv")
            if not pred.empty:
                fpr, tpr, _ = roc_curve(pred["actual"], pred["churn_score"])
                curve = pd.DataFrame({"False positive rate": fpr, "Random Forest": tpr,
                                      "Random baseline": fpr})
                st.line_chart(curve, x="False positive rate", y=["Random Forest", "Random baseline"])
            else:
                show_plot("final_roc_curve.png")
        st.subheader("Confusion matrix")
        matrix = pd.DataFrame([[int(selected["tn"]), int(selected["fp"])],
                               [int(selected["fn"]), int(selected["tp"])]],
                              index=["Actual: Not churn", "Actual: Churn"],
                              columns=["Predicted: Not churn", "Predicted: Churn"])
        st.dataframe(matrix.style.background_gradient(cmap="Blues", axis=None).format("{:d}"))
        st.caption("Rows are actual classes; columns are predictions.")
        with st.expander("Complete holdout evaluation table"):
            table(final)
    st.info("Historical Iranian telecom data. External performance and real-world financial savings have not been validated.")

elif page == "Customer Prediction":
    hero("02 / CUSTOMER DECISION SUPPORT", "Predict Customer Churn",
         "Enter customer measurements, review the model score and choose a retention action.")
    train = load_training()
    st.caption("Use values measured according to the original dataset definitions. Example inputs come from training data only.")
    preset = st.selectbox("Input example", ["Typical values", "Training example: actual churn", "Training example: actual non-churn"])
    if preset == "Typical values":
        example = train[features].median()
        for name in ["complains", "tariff_plan", "age"]:
            example[name] = train[name].mode().iloc[0]
    else:
        label = int(preset == "Training example: actual churn")
        example = train.loc[train["churn"] == label, features].iloc[0]
        st.caption(f"Known historical training label: {label}. This example demonstrates the interface, not independent model performance.")

    values = {}
    ranges = {name: (float(train[name].min()), float(train[name].max())) for name in features}
    suffix = str(["Typical values", "Training example: actual churn", "Training example: actual non-churn"].index(preset))
    groups = [
        ("Account profile", [("subscription_length", "Subscription length (months)"),
          ("charge_amount", "Charge amount level"), ("age", "Age (dataset-coded years)"), ("tariff_plan", "Tariff plan code")]),
        ("Service usage", [("seconds_of_use", "Seconds of use"), ("frequency_of_use", "Frequency of use"),
          ("frequency_of_sms", "Frequency of SMS"), ("distinct_called_numbers", "Distinct called numbers")]),
        ("Customer experience", [("call_failure", "Call failures"), ("complains", "Customer complaint"),
          ("customer_value", "Customer value (dataset measure)")])
    ]
    with st.form("prediction_form"):
        for col, (heading, fields) in zip(st.columns(3), groups):
            with col:
                st.subheader(heading)
                for name, label in fields:
                    key = f"input_{name}_{suffix}"
                    low, high = ranges[name]
                    help_text = f"Observed training range: {low:g} to {high:g}."
                    if name in ("age", "tariff_plan", "complains"):
                        options = sorted(train[name].dropna().astype(int).unique().tolist())
                        display = (lambda x: "Yes" if x == 1 else "No") if name == "complains" else str
                        values[name] = st.selectbox(label, options, index=options.index(int(example[name])),
                                                    format_func=display, key=key, help=help_text)
                    elif name == "customer_value":
                        values[name] = st.number_input(label, min_value=0.0, value=float(example[name]),
                                                       step=0.01, key=key, help=help_text)
                    else:
                        options = dict(min_value=0, value=int(round(example[name])), step=1, key=key, help=help_text)
                        if name == "charge_amount":
                            options["max_value"] = int(high)
                        values[name] = st.number_input(label, **options)
        submitted = st.form_submit_button("Analyze customer risk", type="primary")
    if submitted:
        customer = pd.DataFrame([values])[features]
        score = float(scores_for(customer)[0])
        prediction = int(score >= threshold)
        outside = [name for name, value in values.items() if not ranges[name][0] <= value <= ranges[name][1]]
        st.session_state["prediction_result"] = (customer, score, prediction, outside, preset)
    saved = st.session_state.get("prediction_result")
    if saved and saved[4] == preset:
        customer, score, prediction, outside, _ = saved
        st.subheader("Submitted customer result")
        a, b, c = st.columns(3)
        a.metric("Churn score", f"{score:.4f}")
        b.metric("Decision threshold", f"{threshold:.2f}")
        c.metric("Predicted class", "Churn (1)" if prediction else "Not churn (0)")
        if artifact["score_type"] != "decision_function":
            st.progress(max(0.0, min(1.0, score)))
        if prediction:
            st.error("Flag for retention review")
            st.write("Recommended action: review service issues and customer history; consider an appropriate retention offer after human review.")
        else:
            st.success("Routine monitoring")
            st.write("Recommended action: maintain service quality and normal customer monitoring.")
        if outside:
            st.warning("Outside observed training ranges: " + ", ".join(outside) + ". This prediction may be unreliable.")
        st.warning("The score is not a calibrated probability or a guarantee of customer behavior. The threshold is a cost-sensitive decision rule, not a confidence level.")
        export = customer.assign(churn_score=score, threshold=threshold, predicted_churn=prediction,
                                 model=model_name, score_type=artifact["score_type"])
        with st.expander("Submitted inputs and result"):
            table(export)
        st.download_button("Download prediction CSV", export.to_csv(index=False).encode("utf-8"),
                           file_name="customer_prediction.csv", mime="text/csv")
        st.caption("The displayed result corresponds to the last submitted values. Submit again after editing inputs.")
    st.caption("Customer value is the original dataset measure, not a currency amount. Use consistent historical measurement periods.")

elif page == "Model Comparison":
    hero("03 / MODEL DEVELOPMENT", "Compare Machine Learning Models",
         "Six classifiers, a baseline, and cost-sensitive model selection.")
    initial, tuned, cost_tab = st.tabs(["Initial comparison", "After tuning", "Decision cost"])
    with initial:
        df = results("model_comparison.csv")
        if not df.empty:
            st.bar_chart(df.set_index("model")[["accuracy", "f1", "roc_auc"]], stack=False)
            table(df)
        show_plot("training_vs_validation.png")
        st.caption("Five-fold group-aware cross-validation on training records only.")
    with tuned:
        df = results("tuning_results.csv")
        if not df.empty:
            st.bar_chart(df.set_index("model")[["initial_f1", "f1"]], stack=False)
            table(df)
        st.caption("Tuned validation scores are development results, not independent test scores.")
    with cost_tab:
        df = results("threshold_results.csv")
        if not df.empty:
            st.bar_chart(df.set_index("model")[["default_cost", "optimized_cost"]], stack=False)
            table(df)
        st.info("The final Random Forest was chosen by minimum validation decision cost under the assumed FN:FP cost ratio of 5:1.")

elif page == "Experiments":
    hero("04 / SCIENTIFIC VALIDATION", "Controlled Experiments",
         "Explore scaling, complexity, feature selection, robustness and implementation checks.")
    experiments = {
        "Feature Selection": ("feature_selection_results.csv", None, "All 13 transformed features performed best in the initial KNN experiment."),
        "Feature Scaling": ("scaling_experiment.csv", "scaling_experiment.png", "Scaling substantially improved KNN and SVM on this dataset."),
        "KNN Complexity": ("knn_complexity.csv", "knn_complexity.png", "Very small K may overfit; very large K may underfit."),
        "Decision Tree Complexity": ("tree_complexity.csv", "tree_complexity.png", "Shallow and unrestricted trees illustrate different fitting behavior."),
        "KNN From Scratch": ("knn_scratch_comparison.csv", None, "NumPy KNN was compared with scikit-learn; seven disagreements coincided with possible boundary ties."),
        "Hyperparameter Tuning": ("tuning_results.csv", "tuning_comparison.png", "All tested configurations are retained in all_tuning_trials.csv."),
        "Robustness Testing": ("robustness_results.csv", "robustness_comparison.png", "Missing data and noise degraded performance; the distribution shift is a synthetic simulation."),
        "Cost Sensitivity": ("cost_sensitivity.csv", None, "Alternative hypothetical error-cost ratios were examined on validation predictions.")
    }
    exp = st.selectbox("Experiment", list(experiments))
    filename, image, explanation = experiments[exp]
    st.info(explanation)
    df = results(filename)
    table(df)
    if image:
        show_plot(image)
    if exp == "Robustness Testing":
        show_plot("robustness_cost.png")
    if not df.empty:
        st.download_button("Download experiment results", df.to_csv(index=False).encode("utf-8"), filename, "text/csv")
    st.caption("These experiments use development data, not the independent holdout test set.")

else:
    hero("05 / DATA EXPLORER", "Dataset Analysis",
         "Original UCI Iranian Churn Dataset and the fixed training/test split.")
    df = load_dataset()
    train = load_training()
    a, b, c, d = st.columns(4)
    a.metric("Records", len(df))
    b.metric("Original inputs", len(df.columns) - 1)
    c.metric("Model inputs", len(features))
    d.metric("Missing values", int(df.isna().sum().sum()))
    left, right = st.columns(2)
    with left:
        st.subheader("Class distribution")
        st.bar_chart(df["churn"].value_counts().rename(index={0: "Not churn", 1: "Churn"}).rename("Records"))
    with right:
        st.subheader("Fixed data split")
        st.bar_chart(pd.Series({"Training": len(train), "Holdout": len(df) - len(train)}, name="Records"))
    st.subheader("Training feature summary")
    st.dataframe(train[features].describe().T.round(2))
    with st.expander("Training records preview"):
        table(train.head(20))
    st.subheader("Model features")
    st.write(", ".join(features))
    st.caption("Age group and status were excluded during development; preprocessing transforms the 11 inputs to 13 columns.")
    st.markdown("[Original dataset and documentation — UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset)")
    st.info("Historical Iranian telecom data; the model has not been validated on Palestinian telecom customers or other operators.")
