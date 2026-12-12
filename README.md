# Data Mining Team Project — Regression, Classification & Association Rules

A complete end-to-end Data Mining suite implementing three core machine learning and pattern-mining tasks on real-world datasets, following strict leakage-free preprocessing, train/test validation, cross-validation, evaluation reporting, visualization, and inference on unseen inputs.

---

## Project Objectives

1. Apply proper **Exploratory Data Analysis (EDA)** and **data preprocessing** (duplicate removal, missing-value imputation, encoding, scaling, outlier detection/investigation, class-imbalance analysis, and feature selection) without data leakage.
2. Build, compare, and evaluate multiple models/algorithms across **Regression**, **Classification**, and **Association Rule Mining**.
3. Evaluate performance using domain-appropriate metrics (`MSE`, `RMSE`, `MAE`, `R²` for Regression; `Accuracy`, `Precision`, `Recall`, `F1-Score`, `Confusion Matrix`, `ROC-AUC` for Classification; `Support`, `Confidence`, `Lift` for Association Rules).
4. Generate **actual vs. predicted** comparisons, supporting visualizations, serialized trained models/pipelines, and reusable predictions/recommendations for **new input values**.

---

## Overview of the Three Data Mining Tasks

| Task | Category | Problem Statement | Best Model / Output |
| :--- | :--- | :--- | :--- |
| **1. Car Price Prediction** | **Regression** | Predict used car selling prices (`$`) from vehicle specs, mileage, age, and condition. | **Gradient Boosting** (`RMSE = $19,239.13`, `R² = 0.8180`) |
| **2. Heart Disease Prediction** | **Classification** | Predict binary heart disease presence (`0 = No Disease`, `1 = Heart Disease`) from clinical indicators. | **Logistic Regression** (`Accuracy = 90.16%`, `Recall = 92.86%`, `ROC-AUC = 0.9459`) |
| **3. Market Basket Analysis** | **Association Rules** | Discover co-occurring retail items and cross-sell product rules across customer invoices. | **Apriori** (`382` frequent itemsets, `176` rules, max `Lift = 18.23`) |

---

## Dataset Descriptions & Sources

1. **Used Cars Dataset (`Car Price Prediction/data/used_cars_cleaned.csv`)**
   - **Size:** `4,009` rows × `12` columns (`4,001` rows retained after removing 8 extreme price outliers `>= $500,000`).
   - **Features:** `brand`, `model`, `model_year`, `milage`, `fuel_type`, `engine`, `transmission`, `ext_col`, `int_col`, `accident`, `clean_title`.
   - **Target:** `price` (numeric USD).
   - **Source:** Used Car Price Prediction dataset (cleaned automotive listings).

2. **UCI Heart Disease — Cleveland Processed (`Heart Disease Prediction/heart+disease/processed.cleveland.data`)**
   - **Size:** `303` patient records × `14` clinical attributes (`6` missing cells encoded as `?`: `4` in `ca`, `2` in `thal`).
   - **Features:** `age`, `sex`, `cp`, `trestbps`, `chol`, `fbs`, `restecg`, `thalach`, `exang`, `oldpeak`, `slope`, `ca`, `thal`.
   - **Target:** `target` originally `0–4`, binarized to `0` (No Disease: `164`, `54.13%`) vs. `1` (Heart Disease: `139`, `45.87%`).
   - **Source:** [UCI Machine Learning Repository — Heart Disease Dataset](https://archive.ics.uci.edu/dataset/45/heart+disease) (Robert Detrano, M.D., Ph.D., V.A. Medical Center, Long Beach & Cleveland Clinic Foundation).

3. **Online Retail Dataset (`Market Basket Analysis/Online Retail.xlsx` & `cleaned_retail.zip`)**
   - **Size:** Transnational retail transactions (`522,571` cleaned line items across `19,773` unique invoices and `4,007` distinct products after removing duplicates, cancellations, non-positive values, and non-product service entries).
   - **Key Fields:** `InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`, `Country`.
   - **Source:** [UCI Machine Learning Repository — Online Retail Dataset](https://archive.ics.uci.edu/dataset/352/online+retail) (UK-based non-store online retail, 01/12/2010 – 09/12/2011).

---

## Preprocessing Techniques

### 1. Car Price Prediction (`preprocessing.py`, `feature_engineering.py`)
- **Duplicate Removal:** Checked and removed exact duplicates (`drop_duplicates()`).
- **Missing & Token Normalization:** Standardized tokens (`""`, `"-"`, `"–"`, `"unknown"`, `"not supported"`, `"n/a"`, `"na"`) to `NaN`, imputed numerical columns with **median** and categorical columns with `"Unknown"` inside a train-fitted `ColumnTransformer`.
- **Feature Engineering:** Extracted deterministic numeric features `horsepower`, `engine_liters` (from `engine`), and `car_age` (`2024 - model_year`).
- **Outlier Detection & Handling:** Investigated IQR outliers and extreme prices (`>= $500,000`, e.g., an anomalous `$2,954,083` 2005 Maserati Quattroporte and 7 ultra-rare hypercars); removed these 8 extreme target anomalies before splitting and plotted before/after boxplots.
- **Train/Test Split:** Stratified `80/20` split across price brackets (`3,200` train / `801` test, `random_state=42`).
- **Encoding & Scaling:** `OneHotEncoder(handle_unknown="ignore", min_frequency=5)` for categorical variables; `StandardScaler` for numerical variables; `np.log1p` target transformation during training.
- **Feature Selection:** Train-fitted `SelectPercentile(f_regression, percentile=50)` reducing `423` encoded columns to `211` selected features.

### 2. Heart Disease Prediction (`heart_disease_eda_preprocessing.py` / `.ipynb`)
- **Duplicate Removal:** Verified and removed duplicates before splitting (`0` duplicates in raw `303` rows).
- **Strict Train/Test Split First:** `80/20` stratified split (`242` train / `61` test, `random_state=42`) performed **before** any parameter-learning step to guarantee zero data leakage.
- **Missing Values:** Imputed numerical features (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`, `ca`) with train **median** and categorical/binary features with train **mode** (`SimpleImputer`).
- **Outlier Detection & Capping:** Custom Scikit-learn `IQRCapper` (`custom_transformers.py`) learns `1.5 × IQR` fences on `X_train` continuous variables only and winsorizes extreme readings while preserving all `303` patient records.
- **Encoding & Scaling:** Preserved `0/1` binary flags (`sex`, `fbs`, `exang`), applied `OrdinalEncoder` to `slope`, `OneHotEncoder(handle_unknown="ignore")` to nominal features (`cp`, `restecg`, `thal`), and `StandardScaler` strictly on numerical features.
- **Class Imbalance Analysis:** Verified near-balanced classes (`54.1%` vs. `45.9%`, ratio `1.18:1`) preserved across stratified splits; synthetic resampling (SMOTE) was intentionally omitted to avoid fabricating clinical records.
- **Feature Selection:** Train-fitted `SelectKBest(mutual_info_classif, k=12)` inside the unified `Pipeline` (`models/preprocessing_pipeline.pkl`).

### 3. Market Basket Analysis (`data_preprocessing.py`)
- **Duplicate & Invalid Record Removal:** Removed duplicates, missing `Description` rows, credit/cancelled invoices (`InvoiceNo` starting with `"C"`), non-positive `Quantity <= 0` or `UnitPrice <= 0`, stripped whitespace, and filtered non-product service items (`POSTAGE`, `DOTCOM POSTAGE`, `MANUAL`, `BANK CHARGES`, etc.).
- **Missing Value Handling:** Investigated `CustomerID` nulls (`131,418` rows) and retained them since basket grouping operates strictly by `InvoiceNo`.
- **Outlier Investigation:** Analyzed `Quantity` and `UnitPrice` IQR fences and log-scale distributions (`mba_outlier_investigation.png`); preserved valid wholesale B2B orders since binary (`0/1`) encoding captures item presence rather than quantity magnitude.
- **One-Hot Transaction Encoding:** Pivoted invoices into a binary `19,773 × 4,007` transaction-item matrix (exported in two parts `basket_encoded_part_1.csv` and `basket_encoded_part_2.csv`, plus `basket_encoded.zip`).

---

## Algorithms Used

- **Car Price Prediction:** `LinearRegression`, `DecisionTreeRegressor`, `RandomForestRegressor`, `GradientBoostingRegressor` (with `5-Fold` CV on training data and `80/20` test evaluation).
- **Heart Disease Prediction:** `LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier` (with `Stratified 5-Fold` CV on training data and `80/20` test evaluation).
- **Market Basket Analysis:** `Apriori` frequent itemset mining (`mlxtend.frequent_patterns.apriori` with `min_support=0.02`, `low_memory=True`) and `association_rules` (`metric="lift"`, `min_threshold=1.0`).

---

## Evaluation Metrics

- **Regression:** Mean Squared Error (`MSE`), Root Mean Squared Error (`RMSE`), Mean Absolute Error (`MAE`), and Coefficient of Determination (`R² Score`).
- **Classification:** `Accuracy`, `Precision`, `Recall` (primary clinical focus on positive class `1 = Heart Disease`), `F1-Score`, `Confusion Matrix` (`TN`, `FP`, `FN`, `TP`), and `ROC-AUC`.
- **Association Rules:** `Support`, `Confidence`, and `Lift` (plus `Leverage` and `Conviction` exported in `association_rules.csv`).

---

## Main Results

### 1. Car Price Prediction (`Car Price Prediction/output/model_comparison.csv`)
| Model | MSE | RMSE ($) | MAE ($) | R² Score |
| :--- | ---: | ---: | ---: | ---: |
| **Gradient Boosting (Best)** | **370,144,284.11** | **19,239.13** | **9,085.70** | **0.8180** |
| Linear Regression | 517,019,252.73 | 22,738.06 | 10,453.87 | 0.7458 |
| Random Forest | 554,520,426.92 | 23,548.26 | 9,961.85 | 0.7274 |
| Decision Tree | 788,450,545.34 | 28,079.36 | 12,679.93 | 0.6123 |

### 2. Heart Disease Prediction (`Heart Disease Prediction/Notebook/results/model_comparison.csv`)
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression (Best)** | **0.9016** | **0.8667** | **0.9286** | **0.8966** | **0.9459** |
| Random Forest | 0.8852 | 0.8387 | 0.9286 | 0.8814 | 0.9470 |
| Decision Tree | 0.7705 | 0.7188 | 0.8214 | 0.7667 | 0.8869 |

- **Best Model Confusion Matrix (Logistic Regression, `n=61`):** `TN = 29`, `FP = 4`, `FN = 2`, `TP = 26`.

### 3. Market Basket Analysis (`Market Basket Analysis/output/association_rules.csv`)
- **Total Transactions:** `19,773` | **Total Unique Items:** `4,007` | **Frequent Itemsets (`min_support=0.02`):** `382` | **Association Rules (`lift >= 1.0`):** `176`
- **Top Discovered Rules:**

| Antecedents | Consequents | Support | Confidence | Lift |
| :--- | :--- | ---: | ---: | ---: |
| `PINK REGENCY TEACUP AND SAUCER` | `GREEN REGENCY TEACUP AND SAUCER, ROSES REGENCY TEACUP AND SAUCER` | 0.0274 | 0.7072 | 18.2311 |
| `PINK REGENCY TEACUP AND SAUCER, ROSES REGENCY TEACUP AND SAUCER` | `GREEN REGENCY TEACUP AND SAUCER` | 0.0274 | 0.9047 | 17.6587 |
| `PINK REGENCY TEACUP AND SAUCER` | `GREEN REGENCY TEACUP AND SAUCER` | 0.0320 | 0.8261 | 16.1257 |
| `GARDENERS KNEELING PAD CUP OF TEA` | `GARDENERS KNEELING PAD KEEP CALM` | 0.0276 | 0.7203 | 15.6000 |

---

## Important Visualizations

- **Car Price Prediction (`Car Price Prediction/output/`):**
  - `price_distribution.png`, `price_outliers.png`, `price_outliers_before_after.png`
  - `actual_vs_predicted.png`, `residual_plot.png`, `model_comparison.png`
- **Heart Disease Prediction (`Heart Disease Prediction/Notebook/` & `Notebook/results/`):**
  - EDA & Preprocessing: `fig_01_target_distribution.png` through `fig_14_class_distribution_split.png` (correlations, pair plot, missing values, IQR outlier boxplots, scaling comparison, MI feature selection scores, split class balance)
  - Modeling & Evaluation: `actual_vs_predicted_comparison.png`, `correct_vs_incorrect_counts.png`, `cm_logistic_regression.png`, `cm_decision_tree.png`, `cm_random_forest.png`, `roc_curves_comparison.png`, `model_performance_comparison.png`
- **Market Basket Analysis (`Market Basket Analysis/output/`):**
  - `mba_outlier_investigation.png`, `mba_top_items_and_countries.png`
  - `mba_top_frequent_items.png`, `mba_basket_size_distribution.png`, `mba_rules_scatter.png`, `mba_top_rules_lift.png`

---

## Folder Structure

```text
DMproject/
├── README.md
├── Car Price Prediction/
│   ├── data/
│   │   └── used_cars_cleaned.csv
│   ├── output/                        # Trained models, processed splits, CSV metrics, PNG plots
│   ├── dataset_audit.py
│   ├── feature_engineering.py
│   ├── preprocessing.py
│   ├── models_evaluation.py
│   └── requirements.txt
├── Heart Disease Prediction/
│   ├── heart+disease/                 # Original UCI dataset files (untouched)
│   ├── heart_disease_cleaned.csv      # Clean reference dataset (303 x 21)
│   ├── requirements.txt
│   └── Notebook/
│       ├── custom_transformers.py
│       ├── heart_disease_eda_preprocessing.ipynb
│       ├── heart_disease_eda_preprocessing.py
│       ├── heart_disease_modeling.ipynb
│       ├── heart_disease_modeling.py
│       ├── fig_01_*.png ... fig_14_*.png
│       ├── X_train_*.csv, X_test_*.csv, y_train.csv, y_test.csv, selected_features.*
│       ├── models/                    # preprocessing_pipeline.pkl & trained classifiers
│       └── results/                   # Metric CSVs, predictions CSV, ROC & CM PNGs
└── Market Basket Analysis/
    ├── Online Retail.xlsx             # Original Excel dataset (untouched)
    ├── cleaned_retail.zip             # Cleaned transaction dataset
    ├── transactions.csv
    ├── basket_encoded.zip
    ├── basket_encoded_part_1.csv
    ├── basket_encoded_part_2.csv
    ├── output/                        # Itemsets, rules, recommendations CSVs & PNG plots
    ├── data_preprocessing.py
    ├── apriori_rules.py
    └── requirements.txt
```

---

## Installation Instructions

Install dependencies for each task using Python 3.10+ (tested on Python 3.12):

```bash
pip install -r "Car Price Prediction/requirements.txt"
pip install -r "Heart Disease Prediction/requirements.txt"
pip install -r "Market Basket Analysis/requirements.txt"
```

---

## Exact Commands to Run Each Task

### 1. Car Price Prediction
```bash
python "Car Price Prediction/dataset_audit.py"
python "Car Price Prediction/preprocessing.py"
python "Car Price Prediction/models_evaluation.py"
```

### 2. Heart Disease Prediction
```bash
python "Heart Disease Prediction/Notebook/heart_disease_eda_preprocessing.py"
python "Heart Disease Prediction/Notebook/heart_disease_modeling.py"
```
Or execute the Jupyter notebooks directly from `Heart Disease Prediction/Notebook/`:
```bash
jupyter nbconvert --to notebook --execute --inplace heart_disease_eda_preprocessing.ipynb
jupyter nbconvert --to notebook --execute --inplace heart_disease_modeling.ipynb
```

### 3. Market Basket Analysis
```bash
python "Market Basket Analysis/data_preprocessing.py"
python "Market Basket Analysis/apriori_rules.py"
```
*(Note: `data_preprocessing.py` reads `Online Retail.xlsx` when `openpyxl` is installed and automatically falls back to `cleaned_retail.zip` if `openpyxl` is not available.)*

---

## New Prediction & Recommendation Examples

1. **Car Price Prediction (`predict_new_car` in `models_evaluation.py`):**
   - **Input 1:** `Toyota Camry`, `2022`, `30,000` mi, `203.0HP 2.5L 4-Cylinder`, `Automatic`, `Clean Title: Yes`, `Accident: None reported` → **Predicted Price:** `$31,377.80`
   - **Input 2:** `BMW M3 Base`, `2021`, `18,000` mi, `473.0HP 3.0L Straight 6 Cylinder Engine`, `Automatic`, `Clean Title: Yes` → **Predicted Price:** `$72,530.63`

2. **Heart Disease Prediction (`predict_new_patient` in `heart_disease_modeling.py`):**
   - **High-Risk Input:** `age=62, sex=1, cp=4, trestbps=150, chol=282, fbs=0, restecg=2, thalach=118, exang=1, oldpeak=2.4, slope=2, ca=2, thal=7` → **Predicted:** `Heart Disease (Class 1)` (`99.35%` probability)
   - **Low-Risk Input:** `age=41, sex=0, cp=2, trestbps=118, chol=198, fbs=0, restecg=0, thalach=176, exang=0, oldpeak=0.2, slope=1, ca=0, thal=3` → **Predicted:** `No Heart Disease (Class 0)`

3. **Market Basket Analysis (`recommend_items_for_basket` in `apriori_rules.py`):**
   - **Basket `["PINK REGENCY TEACUP AND SAUCER"]`** → Recommends `GREEN REGENCY TEACUP AND SAUCER` (`Confidence: 0.8261`, `Lift: 16.13`), `ROSES REGENCY TEACUP AND SAUCER` (`Confidence: 0.7817`, `Lift: 14.51`).
   - **Basket `["ALARM CLOCK BAKELIKE GREEN"]`** → Recommends `ALARM CLOCK BAKELIKE RED` (`Confidence: 0.6531`, `Lift: 12.29`), `ALARM CLOCK BAKELIKE PINK` (`Confidence: 0.4265`, `Lift: 10.77`).

---

## Team Members

- **[Team Member 1 Name]** — Regression: Car Price Prediction
- **[Team Member 2 Name]** — Classification: Heart Disease Prediction
- **[Team Member 3 Name]** — Association Rules: Market Basket Analysis
- **[Team Member 4 Name]** — Integration, Documentation & Presentation *(add/remove rows as needed)*
