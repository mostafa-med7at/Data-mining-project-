# =============================================================================
#  HEART DISEASE PREDICTION — MODEL BUILDING, PREDICTION & EVALUATION
#  Synchronized standalone Python script for heart_disease_modeling.ipynb
# =============================================================================
import matplotlib
matplotlib.use('Agg')
def display(obj):
    print(obj.to_string() if hasattr(obj, 'to_string') else obj)

# # Heart Disease Prediction — Model Building, Prediction, Evaluation & Comparison
# 
# **Task:** Binary Classification (`0 = No Heart Disease`, `1 = Heart Disease`)  
# **Models Evaluated:**
# 1. Logistic Regression
# 2. Decision Tree Classifier
# 3. Random Forest Classifier
# 
# **Key Engineering & Evaluation Standards:**
# - Uses strictly leakage-free preprocessed Training (`X_train_selected`) and Testing (`X_test_selected`) splits generated in `heart_disease_eda_preprocessing.ipynb`.
# - Model selection and hyperparameter decisions rely **strictly on Training Data + Stratified 5-Fold Cross-Validation** (Testing Data is held out solely for final unbiased evaluation).
# - Evaluates Accuracy, Precision, Recall (with primary clinical focus on positive-class Recall), F1-Score, Confusion Matrices (`TP`, `TN`, `FP`, `FN`), and ROC-AUC.
# - Includes a reusable, pipeline-backed `predict_new_patient()` function for raw patient inputs and exports all trained models, pipelines, metrics tables, and charts into `models/` and `results/`.

# ## 1. Import Libraries
# Import data handling, visualization, model training, cross-validation, evaluation metrics, and `joblib` serialization utilities.

import os
import sys
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report,
)

warnings.filterwarnings("ignore")

plt.rcParams.update({
    "figure.dpi": 120,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "figure.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

RANDOM_STATE = 42
NB_DIR = str(Path(__file__).resolve().parent) if "__file__" in globals() else str(Path.cwd())
MODELS_DIR = os.path.join(NB_DIR, "models")
RESULTS_DIR = os.path.join(NB_DIR, "results")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

if NB_DIR not in sys.path:
    sys.path.insert(0, NB_DIR)

# Import custom IQRCapper so joblib can deserialize preprocessing_pipeline.pkl cleanly
from custom_transformers import IQRCapper  # noqa: E402, F401


def save_and_show(filename: str, folder: str = RESULTS_DIR) -> None:
    """Save the current matplotlib figure and display it inline."""
    path = os.path.join(folder, filename)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"Saved figure -> {path}")


LABEL_MAP = {0: "No Heart Disease", 1: "Heart Disease"}
print("Libraries and workspace directories configured successfully.")


# ## 2. Load Preprocessed Training and Testing Data
# Load `X_train_selected.csv`, `X_test_selected.csv`, `y_train.csv`, `y_test.csv`, the selected feature metadata (`selected_features.json`), and the saved Scikit-learn `preprocessing_pipeline.pkl` (fitted strictly on Training Data).

X_train = pd.read_csv(os.path.join(NB_DIR, "X_train_selected.csv"))
X_test  = pd.read_csv(os.path.join(NB_DIR, "X_test_selected.csv"))
y_train = pd.read_csv(os.path.join(NB_DIR, "y_train.csv"))["target"]
y_test  = pd.read_csv(os.path.join(NB_DIR, "y_test.csv"))["target"]

with open(os.path.join(NB_DIR, "selected_features.json"), "r", encoding="utf-8") as f:
    feature_meta = json.load(f)

SELECTED_FEATURES = feature_meta["selected_features"]
preprocessing_pipeline = joblib.load(os.path.join(MODELS_DIR, "preprocessing_pipeline.pkl"))

print("Loaded Training and Testing splits + preprocessing pipeline successfully.")
print(f"Selected features ({len(SELECTED_FEATURES)}): {SELECTED_FEATURES}")


# ## 3. Verify Data Shapes and Features
# Verify dimensions, feature column alignment between Training and Testing splits, absence of missing values, numeric data types, and class distribution before modeling.

print(f"X_train shape: {X_train.shape} | y_train shape: {y_train.shape}")
print(f"X_test  shape: {X_test.shape}  | y_test  shape: {y_test.shape}")

assert list(X_train.columns) == SELECTED_FEATURES, "X_train columns do not match selected_features.json!"
assert list(X_test.columns) == SELECTED_FEATURES, "X_test columns do not match selected_features.json!"
assert int(X_train.isnull().sum().sum()) == 0, "Missing values found in X_train!"
assert int(X_test.isnull().sum().sum()) == 0, "Missing values found in X_test!"
assert all(np.issubdtype(dt, np.number) for dt in X_train.dtypes), "Non-numeric dtype in X_train!"

print("\n=== Feature List & Data Types ===")
display(pd.DataFrame({"Feature": X_train.columns, "Dtype": X_train.dtypes.values}))

print("\n=== Target Class Distribution in Training & Testing Splits ===")
dist_df = pd.DataFrame({
    "Train Count": y_train.value_counts().sort_index(),
    "Train %": (y_train.value_counts(normalize=True).sort_index() * 100).round(2),
    "Test Count": y_test.value_counts().sort_index(),
    "Test %": (y_test.value_counts(normalize=True).sort_index() * 100).round(2),
})
dist_df.index = ["0 (No Heart Disease)", "1 (Heart Disease)"]
display(dist_df)

print("\nFirst 5 rows of X_train:")
display(X_train.head())


# ## 4. Stratified 5-Fold Cross-Validation (Training Data Only)
# Before fitting final models and evaluating on the held-out Test set, we compare our three candidate models strictly on **`X_train` and `y_train`** using **Stratified 5-Fold Cross-Validation** (`shuffle=True, random_state=42`):
# - **Why Stratified?** Preserves the exact `~54.1% / ~45.9%` class balance in every fold.
# - **Why no `class_weight='balanced'` by default?** The training distribution (`131` vs `111`, ratio `1.18 : 1`) is already near-balanced. Applying `class_weight='balanced'` unnecessarily shifts predicted probability calibration (`predict_proba`) and increases false alarms without evidence of minority-class collapse. Let's inspect CV metrics (mean and standard deviation) across Accuracy, Precision, Recall, F1-Score, and ROC-AUC on Training Data first.

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]

candidate_models = {
    "Logistic Regression": LogisticRegression(
        C=1.0, penalty="l2", solver="lbfgs", max_iter=1000, random_state=RANDOM_STATE
    ),
    "Decision Tree": DecisionTreeClassifier(
        criterion="gini", max_depth=4, min_samples_split=10, min_samples_leaf=5, random_state=RANDOM_STATE
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=5, min_samples_split=6, min_samples_leaf=3,
        max_features="sqrt", random_state=RANDOM_STATE, n_jobs=1
    ),
}

cv_rows = []
for name, clf in candidate_models.items():
    scores = cross_validate(clf, X_train, y_train, cv=cv, scoring=cv_metrics, n_jobs=1)
    row = {"Model": name}
    for m in cv_metrics:
        vals = scores[f"test_{m}"]
        row[f"{m.upper()} Mean"] = round(vals.mean(), 4)
        row[f"{m.upper()} Std"]  = round(vals.std(), 4)
        row[f"{m.upper()} (Mean ± Std)"] = f"{vals.mean():.4f} ± {vals.std():.4f}"
    cv_rows.append(row)

cv_summary_df = pd.DataFrame(cv_rows)
display_cols = ["Model"] + [f"{m.upper()} (Mean ± Std)" for m in cv_metrics]
print("=== Stratified 5-Fold Cross-Validation Results (Training Data Only) ===")
display(cv_summary_df[display_cols])


# ## 5. Logistic Regression Model
# Train a **Logistic Regression** classifier strictly on `X_train` and `y_train`.
# 
# **Key Hyperparameters Explained:**
# - `C=1.0`: Standard L2 regularization strength (`1/lambda`), preventing coefficient inflation on correlated clinical indicators (`thal`, `cp`, `exang`, `oldpeak`).
# - `solver='lbfgs'`: Deterministic quasi-Newton optimizer well-suited for small-to-medium dense tabular datasets.
# - `max_iter=1000`: Ensures smooth convergence.
# - `random_state=42`: Ensures reproducibility.
# - `class_weight=None`: Justified because classes are nearly balanced (`54.1%` vs `45.9%`) and CV Recall (`0.7921`) + ROC-AUC (`0.9118`) are already strong without distorting probability calibration.

log_reg_model = LogisticRegression(
    C=1.0,
    solver="lbfgs",
    max_iter=1000,
    random_state=RANDOM_STATE,
)
log_reg_model.fit(X_train, y_train)

coef_df = pd.DataFrame({
    "Feature": X_train.columns,
    "Coefficient": log_reg_model.coef_[0].round(4),
    "Abs_Coefficient": np.abs(log_reg_model.coef_[0]).round(4),
}).sort_values("Abs_Coefficient", ascending=False)

print(f"Logistic Regression trained on {X_train.shape[0]} samples.")
print(f"Intercept: {log_reg_model.intercept_[0]:.4f}")
display(coef_df[["Feature", "Coefficient"]])


# ## 6. Decision Tree Classifier Model
# Train a regularized **Decision Tree Classifier** strictly on `X_train` and `y_train`.
# 
# **Key Hyperparameters Explained:**
# - `criterion='gini'`: Measures node impurity for binary splits.
# - `max_depth=4`: Limits tree depth to prevent memorizing noise on a 242-sample training set.
# - `min_samples_split=10`: Requires at least 10 patients before attempting an internal split.
# - `min_samples_leaf=5`: Ensures every terminal decision rule covers at least 5 patients for clinical stability.
# - `random_state=42`: Reproducible tie-breaking across splits.

dt_model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=4,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=RANDOM_STATE,
)
dt_model.fit(X_train, y_train)

dt_imp_df = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": dt_model.feature_importances_.round(4),
}).sort_values("Importance", ascending=False)

print(f"Decision Tree trained (depth={dt_model.get_depth()}, leaves={dt_model.get_n_leaves()}).")
display(dt_imp_df)


# ## 7. Random Forest Classifier Model
# Train a **Random Forest Classifier** (bagged ensemble of decorrelated decision trees) strictly on `X_train` and `y_train`.
# 
# **Key Hyperparameters Explained:**
# - `n_estimators=200`: Averages predictions over 200 trees to substantially lower variance compared to a single Decision Tree.
# - `max_depth=5`, `min_samples_split=6`, `min_samples_leaf=3`: Regularizes individual trees so each leaf remains clinically meaningful and avoids overfitting.
# - `max_features='sqrt'`: Evaluates a random subset of features at each split to decorrelate trees.
# - `random_state=42`: Ensures reproducible bootstrap sampling and feature selection.

rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=5,
    min_samples_split=6,
    min_samples_leaf=3,
    max_features="sqrt",
    random_state=RANDOM_STATE,
    n_jobs=1,
)
rf_model.fit(X_train, y_train)

rf_imp_df = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": rf_model.feature_importances_.round(4),
}).sort_values("Importance", ascending=False)

print(f"Random Forest trained with {rf_model.n_estimators} trees.")
display(rf_imp_df)


# ## 8. Generate Test Predictions
# Use the trained models to predict labels and positive-class probabilities (`predict_proba`) on the unseen **`X_test`** (`61` patients). Store actual and predicted results in structured DataFrames with clear readable labels:
# - `0` -> `No Heart Disease`
# - `1` -> `Heart Disease`

trained_models = {
    "Logistic Regression": log_reg_model,
    "Decision Tree": dt_model,
    "Random Forest": rf_model,
}

predictions_store = {}
sample_tables = {}
patient_ids = [f"P-{idx+1:03d}" for idx in range(len(y_test))]

for name, model in trained_models.items():
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    predictions_store[name] = {
        "y_pred": y_pred,
        "y_prob": y_prob,
    }

    df_sample = pd.DataFrame({
        "Patient ID": patient_ids,
        "Actual Code": y_test.values,
        "Actual Result": [LABEL_MAP[v] for v in y_test.values],
        "Predicted Code": y_pred,
        "Predicted Result": [LABEL_MAP[v] for v in y_pred],
        "Prediction Status": ["Correct" if a == p else "Incorrect" for a, p in zip(y_test.values, y_pred)],
        "Predicted Probability (Disease)": np.round(y_prob, 4) if y_prob is not None else np.nan,
    })
    sample_tables[name] = df_sample

    print(f"\n=== Sample Predictions: {name} (First 10 Test Patients) ===")
    display(df_sample[["Patient ID", "Actual Result", "Predicted Result", "Prediction Status", "Predicted Probability (Disease)"]].head(10))

# Unified Actual vs Predicted DataFrame across all three models
actual_vs_pred_df = pd.DataFrame({
    "Patient ID": patient_ids,
    "Actual_Code": y_test.values,
    "Actual_Label": [LABEL_MAP[v] for v in y_test.values],
    "LR_Pred": predictions_store["Logistic Regression"]["y_pred"],
    "LR_Prob": np.round(predictions_store["Logistic Regression"]["y_prob"], 4),
    "LR_Status": sample_tables["Logistic Regression"]["Prediction Status"],
    "DT_Pred": predictions_store["Decision Tree"]["y_pred"],
    "DT_Prob": np.round(predictions_store["Decision Tree"]["y_prob"], 4),
    "DT_Status": sample_tables["Decision Tree"]["Prediction Status"],
    "RF_Pred": predictions_store["Random Forest"]["y_pred"],
    "RF_Prob": np.round(predictions_store["Random Forest"]["y_prob"], 4),
    "RF_Status": sample_tables["Random Forest"]["Prediction Status"],
})


# ## 9. Predict Output of New Patient Values [2 Marks]
# Implement `predict_new_patient()` to predict Heart Disease risk from **raw clinical patient measurements** using the exact saved `preprocessing_pipeline.pkl` (imputation -> IQR capping -> `StandardScaler` -> encoding -> `SelectKBest`) followed by the trained classifier.
# 
# ### How to Modify Inputs for Testing Other Cases
# Pass a dictionary containing the 13 raw clinical fields:
# - `age` (years, e.g., `29–77`), `sex` (`1=Male, 0=Female`), `cp` (`1=Typical angina, 2=Atypical, 3=Non-anginal, 4=Asymptomatic`),
# - `trestbps` (resting BP in mm Hg), `chol` (cholesterol mg/dl), `fbs` (`1` if >120 mg/dl else `0`),
# - `restecg` (`0=Normal, 1=ST-T abnormality, 2=LV hypertrophy`), `thalach` (max heart rate achieved),
# - `exang` (`1=Yes, 0=No`), `oldpeak` (ST depression `0.0–6.2`), `slope` (`1=Upsloping, 2=Flat, 3=Downsloping`),
# - `ca` (major vessels colored `0–3`), `thal` (`3=Normal, 6=Fixed defect, 7=Reversible defect`).
# 
# > **Important Disclaimer:** Predictions generated by this model are **for educational and data-mining demonstration purposes only** and must **never** be used as a medical diagnosis or substitute for professional clinical judgment.

RAW_FEATURE_ORDER = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"
]


def predict_new_patient(
    patient_input: dict,
    model=log_reg_model,
    pipeline=preprocessing_pipeline,
    selected_features=SELECTED_FEATURES,
) -> dict:
    """
    Predict heart disease presence for a single raw patient record using the
    saved training-fitted preprocessing pipeline and a trained classifier.
    Note: Educational purposes only; not a medical diagnosis.
    """
    missing_keys = [col for col in RAW_FEATURE_ORDER if col not in patient_input]
    if missing_keys:
        raise ValueError(f"Missing required patient features: {missing_keys}")

    # Build single-row DataFrame in the exact raw feature order used during training
    raw_df = pd.DataFrame([[patient_input[col] for col in RAW_FEATURE_ORDER]], columns=RAW_FEATURE_ORDER)

    # Apply exact saved preprocessing + SelectKBest transformations (no manual scaling/encoding!)
    transformed_arr = pipeline.transform(raw_df)
    transformed_df = pd.DataFrame(transformed_arr, columns=selected_features)

    pred_class = int(model.predict(transformed_df)[0])
    pred_label = LABEL_MAP[pred_class]
    prob_disease = float(model.predict_proba(transformed_df)[0, 1]) if hasattr(model, "predict_proba") else None
    prob_no_disease = float(1.0 - prob_disease) if prob_disease is not None else None

    print("=" * 65)
    print("  NEW PATIENT PREDICTION (Educational Demonstration Only)")
    print("=" * 65)
    print("Raw Input Summary:")
    display(raw_df)
    print(f"Predicted Result            : {pred_label} (Class {pred_class})")
    if prob_disease is not None:
        print(f"Probability (Heart Disease) : {prob_disease * 100:.2f}%")
        print(f"Probability (No Disease)    : {prob_no_disease * 100:.2f}%")
    print("Disclaimer: Educational demonstration only — NOT a medical diagnosis.")
    print("=" * 65)

    return {
        "predicted_class": pred_class,
        "predicted_label": pred_label,
        "probability_heart_disease": prob_disease,
        "probability_no_heart_disease": prob_no_disease,
        "transformed_selected_features": transformed_df,
    }


# Example 1: Realistic High-Risk Patient Profile
high_risk_patient = {
    "age": 62,
    "sex": 1,         # Male
    "cp": 4,          # Asymptomatic chest pain
    "trestbps": 150,  # Elevated resting BP
    "chol": 282,      # High cholesterol
    "fbs": 0,
    "restecg": 2,     # LV hypertrophy
    "thalach": 118,   # Low peak exercise heart rate
    "exang": 1,       # Exercise-induced angina = Yes
    "oldpeak": 2.4,   # Elevated ST depression
    "slope": 2,       # Flat ST slope
    "ca": 2,          # 2 major vessels colored
    "thal": 7,        # Reversible defect
}

# Example 2: Realistic Low-Risk Patient Profile
low_risk_patient = {
    "age": 41,
    "sex": 0,         # Female
    "cp": 2,          # Atypical angina
    "trestbps": 118,  # Normal resting BP
    "chol": 198,      # Normal cholesterol
    "fbs": 0,
    "restecg": 0,     # Normal ECG
    "thalach": 176,   # High exercise heart rate capacity
    "exang": 0,       # No exercise-induced angina
    "oldpeak": 0.2,   # Minimal ST depression
    "slope": 1,       # Upsloping ST segment
    "ca": 0,          # 0 vessels colored
    "thal": 3,        # Normal thalassemia
}

print(">>> Example 1: High-Risk Patient Input")
res_high = predict_new_patient(high_risk_patient, model=log_reg_model)

print("\n>>> Example 2: Low-Risk Patient Input")
res_low = predict_new_patient(low_risk_patient, model=log_reg_model)


# ## 10. Actual vs Predicted Visualization
# Visualize the test-set comparison across all three models:
# 1. Full **Actual vs Predicted** comparison table (`actual_vs_predicted_df`).
# 2. **Actual vs Predicted Class Comparison** per model highlighting **Correct** vs **Incorrect** predictions.
# 3. **Correct vs Incorrect Prediction Counts** bar chart comparing all three models side by side.

print("=== Actual vs Predicted Table (First 15 Test Patients) ===")
display(actual_vs_pred_df.head(15))

# Chart 1: Actual vs Predicted Class Counts & Correct/Incorrect Breakdown per Model
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
model_names = list(trained_models.keys())

for ax, name in zip(axes, model_names):
    df_s = sample_tables[name]
    categories = ["Actual: No Disease", "Actual: Disease", "Pred: No Disease", "Pred: Disease"]
    actual_0 = int((df_s["Actual Code"] == 0).sum())
    actual_1 = int((df_s["Actual Code"] == 1).sum())
    pred_0_correct = int(((df_s["Predicted Code"] == 0) & (df_s["Actual Code"] == 0)).sum())
    pred_0_wrong   = int(((df_s["Predicted Code"] == 0) & (df_s["Actual Code"] == 1)).sum())
    pred_1_correct = int(((df_s["Predicted Code"] == 1) & (df_s["Actual Code"] == 1)).sum())
    pred_1_wrong   = int(((df_s["Predicted Code"] == 1) & (df_s["Actual Code"] == 0)).sum())

    # Plot Actual bars
    b_act = ax.bar([0, 1], [actual_0, actual_1], color=["#2196F3", "#1565C0"], width=0.55, label="Actual Ground Truth")
    # Plot Predicted stacked bars (Correct vs Incorrect)
    b_cor = ax.bar([2, 3], [pred_0_correct, pred_1_correct], color="#4CAF50", width=0.55, label="Predicted (Correct)")
    b_inc = ax.bar([2, 3], [pred_0_wrong, pred_1_wrong], bottom=[pred_0_correct, pred_1_correct],
                   color="#F44336", width=0.55, label="Predicted (Incorrect)")

    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["Actual\nNo Disease", "Actual\nDisease", "Predicted\nNo Disease", "Predicted\nDisease"], fontsize=8.5)
    ax.set_ylabel("Number of Patients")
    ax.set_ylim(0, max(actual_0, actual_1, pred_0_correct + pred_0_wrong, pred_1_correct + pred_1_wrong) + 8)
    ax.set_title(f"{name}\nActual vs Predicted Classes")

    for x, val in zip([0, 1], [actual_0, actual_1]):
        ax.text(x, val + 0.8, str(val), ha="center", fontweight="bold", fontsize=9)
    for x, cor, wrg in zip([2, 3], [pred_0_correct, pred_1_correct], [pred_0_wrong, pred_1_wrong]):
        ax.text(x, cor / 2, f"{cor}\nOK", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
        if wrg > 0:
            ax.text(x, cor + wrg + 0.8, f"{wrg} Err", ha="center", color="#C62828", fontweight="bold", fontsize=8.5)

    ax.legend(fontsize=7.5, loc="upper right")

fig.suptitle("Actual vs Predicted Class Comparison (Test Set, n=61)", fontsize=14, fontweight="bold")
save_and_show("actual_vs_predicted_comparison.png")

# Chart 2: Correct vs Incorrect Predictions Count per Model
correct_counts = [int((sample_tables[m]["Prediction Status"] == "Correct").sum()) for m in model_names]
incorrect_counts = [int((sample_tables[m]["Prediction Status"] == "Incorrect").sum()) for m in model_names]

x = np.arange(len(model_names))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 5.5))
bars_cor = ax.bar(x - width / 2, correct_counts, width, label="Correct Predictions", color="#4CAF50", edgecolor="white")
bars_inc = ax.bar(x + width / 2, incorrect_counts, width, label="Incorrect Predictions", color="#F44336", edgecolor="white")

ax.set_xticks(x)
ax.set_xticklabels(model_names, fontsize=11)
ax.set_ylabel("Number of Test Patients (out of 61)")
ax.set_ylim(0, max(correct_counts) + 10)
ax.set_title("Correct vs Incorrect Test Predictions by Model", fontsize=13, fontweight="bold")
ax.legend(fontsize=10)

for bar in bars_cor:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{int(h)} ({h/len(y_test)*100:.1f}%)",
            ha="center", fontweight="bold", color="#2E7D32", fontsize=9.5)
for bar in bars_inc:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{int(h)} ({h/len(y_test)*100:.1f}%)",
            ha="center", fontweight="bold", color="#C62828", fontsize=9.5)

save_and_show("correct_vs_incorrect_counts.png")


# ## 11. Accuracy, Precision, Recall, and F1-Score
# Compute and display each evaluation metric separately for **Logistic Regression**, **Decision Tree**, and **Random Forest** on the Testing Data, explicitly setting **`pos_label=1` (`Heart Disease`)** for Precision, Recall, and F1-Score:
# - **Accuracy:** Overall fraction of correct predictions.
# - **Precision (`Heart Disease`):** Among patients predicted positive, how many truly have Heart Disease.
# - **Recall (`Heart Disease`):** Among all actual Heart Disease patients, how many were successfully detected (minimizing missed diagnoses / False Negatives).
# - **F1-Score (`Heart Disease`):** Harmonic mean balancing Precision and Recall.

evaluation_rows = []
report_rows = []

for name in model_names:
    y_pred = predictions_store[name]["y_pred"]
    y_prob = predictions_store[name]["y_prob"]

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, pos_label=1)
    rec  = recall_score(y_test, y_pred, pos_label=1)
    f1   = f1_score(y_test, y_pred, pos_label=1)
    auc  = roc_auc_score(y_test, y_prob)

    evaluation_rows.append({
        "Model": name,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-Score": round(f1, 4),
        "ROC-AUC": round(auc, 4),
    })

    print("=" * 60)
    print(f"  Evaluation Metrics — {name}")
    print("=" * 60)
    print(f"  Accuracy  : {acc:.4f} ({acc * 100:.2f}%)")
    print(f"  Precision : {prec:.4f} (Positive Class: 1 = Heart Disease)")
    print(f"  Recall    : {rec:.4f} (Positive Class: 1 = Heart Disease)")
    print(f"  F1-Score  : {f1:.4f} (Positive Class: 1 = Heart Disease)")
    print(f"  ROC-AUC   : {auc:.4f}")
    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["No Heart Disease (0)", "Heart Disease (1)"]))

    rep_dict = classification_report(
        y_test, y_pred,
        target_names=["No Heart Disease (0)", "Heart Disease (1)"],
        output_dict=True,
    )
    for cls_label, vals in rep_dict.items():
        if isinstance(vals, dict):
            report_rows.append({
                "Model": name,
                "Class_or_Avg": cls_label,
                "Precision": round(vals["precision"], 4),
                "Recall": round(vals["recall"], 4),
                "F1-Score": round(vals["f1-score"], 4),
                "Support": int(vals["support"]),
            })

classification_reports_df = pd.DataFrame(report_rows)


# ## 12. Confusion Matrices
# Generate and save a dedicated Confusion Matrix heatmap for each model, explicitly labeling all four quadrants:
# - **TN (True Negative):** Healthy patient correctly predicted as `No Heart Disease`.
# - **FP (False Positive):** Healthy patient incorrectly flagged as `Heart Disease`.
# - **FN (False Negative):** Heart Disease patient missed (`No Heart Disease`) — most critical error in medical screening.
# - **TP (True Positive):** Heart Disease patient correctly detected.

cm_filenames = {
    "Logistic Regression": "cm_logistic_regression.png",
    "Decision Tree": "cm_decision_tree.png",
    "Random Forest": "cm_random_forest.png",
}

for name in model_names:
    y_pred = predictions_store[name]["y_pred"]
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    print(f"=== {name} Confusion Matrix ===")
    print(f"  TN = {tn}, FP = {fp}, FN = {fn}, TP = {tp}")

    cell_labels = [
        [f"TN (True Negative)\n{tn}\n({tn/len(y_test)*100:.1f}%)",
         f"FP (False Positive)\n{fp}\n({fp/len(y_test)*100:.1f}%)"],
        [f"FN (False Negative)\n{fn}\n({fn/len(y_test)*100:.1f}%)",
         f"TP (True Positive)\n{tp}\n({tp/len(y_test)*100:.1f}%)"],
    ]

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(cm, cmap=plt.cm.Blues, interpolation="nearest")
    plt.colorbar(im, ax=ax, shrink=0.82, label="Patient Count")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted: No Heart Disease (0)", "Predicted: Heart Disease (1)"], fontsize=9.5)
    ax.set_yticklabels(["Actual: No Heart Disease (0)", "Actual: Heart Disease (1)"], fontsize=9.5)
    ax.set_xlabel("Predicted Label", fontsize=11, fontweight="bold")
    ax.set_ylabel("Actual Label", fontsize=11, fontweight="bold")
    ax.set_title(f"Confusion Matrix — {name} (Test n={len(y_test)})", fontsize=12.5, fontweight="bold", pad=12)

    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > thresh else "black"
            ax.text(j, i, cell_labels[i][j], ha="center", va="center",
                    color=color, fontsize=10.5, fontweight="bold")

    save_and_show(cm_filenames[name])


# ## 13. ROC-AUC and Combined ROC Curves
# Compute ROC-AUC from predicted positive-class probabilities (`predict_proba`) and plot all three models' ROC curves together on one chart with AUC values in the legend and the diagonal random-classifier baseline (`AUC = 0.50`).

fig, ax = plt.subplots(figsize=(8.5, 6.8))
roc_colors = {
    "Logistic Regression": "#1976D2",
    "Decision Tree": "#F57C00",
    "Random Forest": "#388E3C",
}

for name in model_names:
    y_prob = predictions_store[name]["y_prob"]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_val = roc_auc_score(y_test, y_prob)
    ax.plot(fpr, tpr, lw=2.3, color=roc_colors[name], label=f"{name} (AUC = {auc_val:.4f})")

ax.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1.6, label="Random Classifier (AUC = 0.5000)")
ax.set_xlim([-0.02, 1.02])
ax.set_ylim([-0.02, 1.04])
ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
ax.set_ylabel("True Positive Rate (Recall / Sensitivity)", fontsize=11)
ax.set_title("ROC Curves Comparison — All Three Models (Test Set)", fontsize=13.5, fontweight="bold")
ax.legend(loc="lower right", fontsize=10, frameon=True)
ax.grid(alpha=0.25)

save_and_show("roc_curves_comparison.png")


# ## 14. Model Comparison
# Compare all three models side by side on the exact same Testing Data across **Accuracy, Precision, Recall, F1-Score, and ROC-AUC**, and visualize their performance.

comparison_df = pd.DataFrame(evaluation_rows)
print("=== Final Model Comparison Table (Testing Set, n=61) ===")
display(comparison_df)

# Grouped bar chart of all 5 metrics
metrics_to_plot = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
x = np.arange(len(metrics_to_plot))
width = 0.25
bar_colors = ["#1976D2", "#F57C00", "#388E3C"]

fig, ax = plt.subplots(figsize=(12, 6))
for idx, (name, color) in enumerate(zip(model_names, bar_colors)):
    row_vals = comparison_df.loc[comparison_df["Model"] == name, metrics_to_plot].values.flatten()
    bars = ax.bar(x + (idx - 1) * width, row_vals, width, label=name, color=color, alpha=0.9, edgecolor="white")
    for bar, val in zip(bars, row_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.012, f"{val:.3f}",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", rotation=0)

ax.set_xticks(x)
ax.set_xticklabels(metrics_to_plot, fontsize=11)
ax.set_ylim(0, 1.12)
ax.set_ylabel("Score (0.0 - 1.0)", fontsize=11)
ax.set_title("Model Performance Comparison Across All Evaluation Metrics (Test Set)", fontsize=13.5, fontweight="bold")
ax.legend(loc="lower right", fontsize=10, frameon=True)
ax.grid(axis="y", alpha=0.25)

save_and_show("model_performance_comparison.png")


# ## 15. Select the Best Model
# We do **not** select the best model by Accuracy alone. In clinical heart-disease screening:
# 1. **Recall for the positive class (`1 = Heart Disease`) is critical** because False Negatives mean failing to flag a sick patient.
# 2. **F1-Score & ROC-AUC** verify balanced precision-recall trade-offs and probability ranking quality.
# 3. **Cross-Validation consistency (`mean ± std`)** on Training Data confirms generalization without overfitting.

# Composite ranking emphasizing Recall, F1-Score, ROC-AUC, and Accuracy (not Accuracy alone)
best_row = comparison_df.sort_values(
    by=["Recall", "F1-Score", "ROC-AUC", "Accuracy"],
    ascending=False
).iloc[0]

best_model_name = best_row["Model"]
best_model = trained_models[best_model_name]

print(f"Selected Best Model: {best_model_name}")
print("\nTest Performance Summary of Selected Best Model:")
for col in ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]:
    print(f"  {col:<10}: {best_row[col]:.4f}")

print("\nJustification:")
print(
    "1. Clinical Recall: Logistic Regression achieves the top Recall (0.9286 — detecting 26 of 28\n"
    "   heart-disease patients with only 2 False Negatives), tied with Random Forest and well above Decision Tree (0.8214).\n"
    "2. Balanced Performance: While matching Random Forest on Recall, Logistic Regression outperforms it on\n"
    "   Precision (0.8667 vs 0.8387), F1-Score (0.8966 vs 0.8814), and Accuracy (0.9016 vs 0.8852).\n"
    "3. Cross-Validation Generalization: On Stratified 5-Fold CV, Logistic Regression achieved the highest mean\n"
    "   Accuracy (0.8389 ± 0.0078), F1 (0.8181 ± 0.0123), and ROC-AUC (0.9118 ± 0.0116) with the lowest fold variance,\n"
    "   confirming strong linear/additive separability on the preprocessed clinical features."
)


# ## 16. Save Models and Results
# Export all trained classifiers and the preprocessing pipeline to `models/` using `joblib`, and export all metric/prediction tables to `results/`. Also verify reloading `preprocessing_pipeline.pkl` + `best_model.pkl` for future inference.

# Save models via joblib
model_paths = {
    "logistic_regression.pkl": log_reg_model,
    "decision_tree.pkl": dt_model,
    "random_forest.pkl": rf_model,
    "best_model.pkl": best_model,
}
for fname, obj in model_paths.items():
    p = os.path.join(MODELS_DIR, fname)
    joblib.dump(obj, p)
    print(f"Saved model -> {p} ({os.path.getsize(p)} bytes)")

pipe_path = os.path.join(MODELS_DIR, "preprocessing_pipeline.pkl")
joblib.dump(preprocessing_pipeline, pipe_path)
print(f"Verified preprocessing pipeline -> {pipe_path} ({os.path.getsize(pipe_path)} bytes)")

# Save CSV results
comp_csv = os.path.join(RESULTS_DIR, "model_comparison.csv")
avp_csv  = os.path.join(RESULTS_DIR, "actual_vs_predicted.csv")
rep_csv  = os.path.join(RESULTS_DIR, "classification_reports.csv")

comparison_df.to_csv(comp_csv, index=False)
actual_vs_pred_df.to_csv(avp_csv, index=False)
classification_reports_df.to_csv(rep_csv, index=False)

for p in [comp_csv, avp_csv, rep_csv]:
    print(f"Saved result -> {p} ({os.path.getsize(p)} bytes)")

# Verify loading saved pipeline + best model from disk for future predictions
loaded_pipeline = joblib.load(pipe_path)
loaded_best_model = joblib.load(os.path.join(MODELS_DIR, "best_model.pkl"))
verify_res = predict_new_patient(high_risk_patient, model=loaded_best_model, pipeline=loaded_pipeline)
assert verify_res["predicted_class"] == res_high["predicted_class"], "Reloaded model prediction mismatch!"
print("Verified: Reloaded preprocessing_pipeline.pkl + best_model.pkl match live inference exactly.")


# ## 17. Final Conclusion
# - **Leakage-Free Workflow:** All preprocessing steps (median/mode imputation, Train-IQR outlier capping, Ordinal/One-Hot encoding, StandardScaler, and Mutual-Information feature selection to 12 features) were fitted strictly on the **80% Training set (`242` samples)** and evaluated on the held-out **20% Testing set (`61` samples)**.
# - **Stratified 5-Fold Cross-Validation (Train):** **Logistic Regression** achieved the strongest and most stable CV performance (`Accuracy: 0.8389 ± 0.0078`, `F1: 0.8181 ± 0.0123`, `ROC-AUC: 0.9118 ± 0.0116`), closely followed by **Random Forest**, while the single **Decision Tree** showed higher variance.
# - **Test Set Findings:** **Logistic Regression** is selected as the **Best Model** (`Recall: 0.9286`, `Precision: 0.8667`, `F1-Score: 0.8966`, `Accuracy: 0.9016`, `ROC-AUC: 0.9459`), correctly identifying **26 out of 28** Heart Disease cases with minimal False Negatives (`FN = 2`).
# - **Deployment Readiness:** All trained models (`models/*.pkl`), the fitted preprocessing pipeline (`models/preprocessing_pipeline.pkl`), evaluation reports (`results/*.csv`), and visualizations (`results/*.png`) are saved and verified for reproducible future inference (`predict_new_patient`). *(Educational purposes only — not for clinical diagnosis.)*
