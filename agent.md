# Agent Instructions — Interactive Machine Learning Classification System

## 1. Project Overview

Build a complete, course-ready project titled:

**Interactive Machine Learning Classification System using Multiple Models**

The deliverable is a **web-based machine learning application** that lets a user:

1. **Load a tabular dataset** (upload a CSV, or use the bundled default dataset).
2. **Choose a target column** and let the app auto-detect feature types.
3. **Train and compare five ML models** on the same data.
4. **Evaluate** them with accuracy, precision, recall, F1-score and confusion matrices.
5. **Select a model, enter feature values, and get a real-time prediction.**

This is an **individual practical assignment** for the course **AI Practical**.

```text
Assignment title : AI Practical Homework — Machine Learning Classification Web App
Due date         : 25-06-2026
Problem type     : Supervised classification (binary by default; multi-class tolerated)
```

The five required models are:

```text
Naive Bayes
Decision Tree
Random Forest
XGBoost
SVM
```

The application must include a **user-friendly web interface** (this project uses
**Streamlit**) that allows users to select a model, input data, and receive
real-time predictions, plus view model-performance comparisons.

> NOTE: This is a **brand-new, standalone project**. Do not depend on or import
> from any other project on the machine. Everything lives in this folder.

---

## 2. Assignment Requirements (must all be satisfied)

From the course brief:

- Use a **tabular dataset** from Kaggle or any open-source repository.
- Apply and compare **five** ML models: Naive Bayes, Decision Tree, Random
  Forest, XGBoost, SVM.
- **Data preprocessing:** missing values, encoding, normalization, train/test split.
- **Evaluate** with accuracy, precision, recall, F1-score, confusion matrix.
- **Compare** models using tables or charts.
- Build a **web app** (Flask, Django, or Streamlit → this project uses Streamlit) with:
  - Upload or select dataset.
  - Select ML model.
  - Train model.
  - Input features for prediction.
  - Display prediction and model performance.

**Bonus features (implement as many as time allows):**

```text
Hyperparameter tuning
Cross-validation
Feature importance
ROC curve
Model saving
Deployment
```

**Deliverables:**

```text
Report (PDF)
Screenshots of the running app
Short video presentation
Live/online presentation
```

---

## 3. Dataset

### 3.1 Default bundled dataset — Heart Disease (UCI / Cleveland)

Default demo dataset: **Heart Disease (Cleveland)** — predict the presence of
heart disease in a patient. Binary classification.

```text
Source (no auth needed):
https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data

Rows     : 303
Columns  : 14 (13 features + target)
Separator: comma
Header   : none (assign names manually)
Missing  : the columns `ca` and `thal` contain "?" for missing values
```

Column names to assign (in order):

```text
age       - age in years
sex       - 1 = male, 0 = female
cp        - chest pain type (1-4)
trestbps  - resting blood pressure (mm Hg)
chol      - serum cholesterol (mg/dl)
fbs       - fasting blood sugar > 120 mg/dl (1/0)
restecg   - resting electrocardiographic results (0-2)
thalach   - maximum heart rate achieved
exang     - exercise-induced angina (1/0)
oldpeak   - ST depression induced by exercise
slope     - slope of the peak exercise ST segment (1-3)
ca        - number of major vessels (0-3) colored by fluoroscopy (has "?")
thal      - 3 = normal, 6 = fixed defect, 7 = reversible defect (has "?")
target    - diagnosis (0 = no disease; 1-4 = disease present)
```

Target processing for the default dataset:

```text
target = 1 if value > 0 else 0    (binarise: any narrowing >50% counts as disease)
```

The data loader must:

1. Download the file if it is not already cached in `data/`.
2. Assign the column names above.
3. Replace `"?"` with NaN.
4. Save a clean copy as `data/heart_disease.csv`.
5. Fall back gracefully (clear error message) if there is no internet AND no
   cached file.

> Kaggle alternatives the user could also upload: `heart.csv` (Kaggle "Heart
> Disease UCI"), the "Heart Failure Prediction" dataset (918 rows), Titanic,
> Pima Diabetes, Telco Customer Churn. The app must handle any of these via upload.

### 3.2 Generic dataset support (required)

The app is **not** hard-coded to Heart Disease. It must:

- Accept **any uploaded CSV** (let the user pick the separator if needed).
- Let the user **choose the target column** from a dropdown.
- **Auto-detect** numeric vs. categorical feature columns.
- Work for **binary or multi-class** targets (metrics must not crash on multi-class;
  ROC curve may be shown for binary only, or one-vs-rest for multi-class).

Keep the default dataset available so the app is demonstrable with one click even
without an upload.

---

## 4. Technology & Environment

```text
Language : Python 3.10+ (tested on 3.12)
Web UI   : Streamlit
ML       : scikit-learn, xgboost
Data     : pandas, numpy
Plots    : matplotlib + seaborn (Streamlit renders them via st.pyplot)
Persist  : joblib
```

`requirements.txt` must include:

```text
streamlit
pandas
numpy
scikit-learn
xgboost
matplotlib
seaborn
joblib
requests
```

Notes:

- `xgboost` is **required** here (the assignment explicitly lists it). It installs
  cleanly via pip wheels on Windows/Linux/Mac.
- Use a virtual environment (`.venv`). Document the exact run command in the README.
- The app must run with:

```bash
streamlit run app.py
```

---

## 5. Project Structure

Create the following structure:

```text
ml-classification-webapp/
│
├── README.md
├── requirements.txt
├── .gitignore
├── app.py                      # Streamlit entry point (the web UI)
│
├── data/
│   └── heart_disease.csv       # bundled default dataset (auto-created on first run)
│
├── src/
│   ├── __init__.py
│   ├── config.py               # paths, constants, model registry, defaults
│   ├── data_loader.py          # download/cache default + read uploaded CSV
│   ├── preprocessing.py        # generic pipeline: impute, encode, scale, split
│   ├── models.py               # the 5 model factories + param grids
│   ├── trainer.py              # train + evaluate + compare (callable from app)
│   ├── evaluate.py             # metrics, confusion matrix, ROC helpers
│   ├── visualize.py            # comparison charts, confusion-matrix & ROC figures
│   └── utils.py                # logging, slugify, IO helpers
│
├── models/                     # saved trained pipelines (*.pkl) — git-ignored
│
├── outputs/                    # optional exported figures/metrics — git-ignored
│
├── reports/
│   ├── report.md
│   └── report.pdf
│
└── screenshots/                # app screenshots for the deliverable
```

The ML logic lives in `src/` (pure, testable, no Streamlit imports). `app.py`
only handles the UI and calls into `src/`. This separation is important: it keeps
the ML reproducible and the UI thin.

---

## 6. Data Loading (`src/data_loader.py`)

Required functions:

1. `load_default_dataset()` → downloads/caches Heart Disease, returns a clean
   DataFrame with the target binarised, target column named `target`.
2. `read_uploaded_csv(file, sep=",")` → reads a user-uploaded CSV into a DataFrame,
   strips whitespace, returns it.
3. `infer_feature_types(df, target)` → returns `(numeric_cols, categorical_cols)`
   by dtype (object/low-cardinality → categorical; numeric dtype → numeric).

Behaviour:

- Create folders automatically if missing.
- Normalise column names (strip, snake_case) for consistency.
- Never fit anything here — loading only.

---

## 7. Preprocessing (`src/preprocessing.py`)

Build a **generic** scikit-learn preprocessing pipeline that adapts to whatever
dataset is loaded. **Fit only on the training split** (no leakage).

Requirements:

- **Target encoding:** if the target is non-numeric, `LabelEncoder` it; keep a
  mapping so predictions can be shown with their original labels.
- **Missing values:** numeric → median impute; categorical → most-frequent (or
  constant `"Unknown"`).
- **Encoding:** `OneHotEncoder(handle_unknown="ignore")` for categorical features.
- **Normalization:** `StandardScaler` for numeric features (required for SVM and
  Naive Bayes to behave well; harmless for trees).
- Assemble with `ColumnTransformer` + `Pipeline`.
- **Train/test split:** `train_test_split(test_size=0.2, random_state=42,
  stratify=y)` (stratify when the target is classification with >1 sample/class).
- Expose a helper to recover **feature names** after one-hot encoding (for feature
  importance).

Function shape (suggested):

```python
build_preprocessor(numeric_cols, categorical_cols, scale=True) -> ColumnTransformer
split_data(X, y, test_size=0.2, random_state=42) -> X_train, X_test, y_train, y_test
```

---

## 8. Models (`src/models.py`)

Provide a **model registry** mapping display name → a builder that returns a fresh
estimator. Each model is wrapped in a full `Pipeline(preprocessor, classifier)` by
the trainer so preprocessing is fit per-fold and per-model without leakage.

The five required models and suggested configurations:

```python
"Naive Bayes"    : GaussianNB()
"Decision Tree"  : DecisionTreeClassifier(max_depth=6, min_samples_leaf=10,
                                          random_state=42)
"Random Forest"  : RandomForestClassifier(n_estimators=300, random_state=42,
                                          n_jobs=-1)
"XGBoost"        : XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                                 subsample=0.9, colsample_bytree=0.9,
                                 eval_metric="logloss", random_state=42, n_jobs=-1)
"SVM"            : SVC(kernel="rbf", probability=True, random_state=42)
```

Notes:

- **SVM:** set `probability=True` so `predict_proba` (and ROC) work. It is slower;
  that is acceptable for these dataset sizes.
- **Naive Bayes:** `GaussianNB` operates on the dense, scaled, one-hot-encoded
  matrix produced by the preprocessor.
- **XGBoost:** if the target is binary, optionally set `scale_pos_weight` for
  imbalance; for multi-class it switches to softmax automatically.
- All models must support `predict`. For ROC/AUC use `predict_proba` when
  available, else `decision_function`.

Also define light **hyperparameter grids** (bonus) for at least Random Forest and
SVM, used with `GridSearchCV`/`RandomizedSearchCV` (small grids, `cv=3-5`,
scoring `f1`/`accuracy`).

---

## 9. Training & Evaluation (`src/trainer.py`, `src/evaluate.py`)

`trainer.py` orchestrates (callable from the Streamlit app, returns plain Python
objects — no UI code):

1. Take a DataFrame, target column, and options (test size, scaling, which models,
   whether to tune).
2. Build X/y, infer feature types, split.
3. For each selected model: build the pipeline, fit on train (optionally tune),
   time the fit, evaluate on test.
4. Return a results structure: per-model fitted pipeline, metrics, confusion
   matrix, predicted probabilities, and a ranked comparison DataFrame.
5. Persist trained pipelines to `models/<model>.pkl` (and a metadata file with the
   target mapping + feature schema) so the **Predict** page can load them.

`evaluate.py` metrics (per model):

```text
accuracy
precision   (average="weighted", zero_division=0)
recall      (average="weighted", zero_division=0)
f1_score    (average="weighted", zero_division=0)
confusion_matrix
roc_auc          (bonus; binary: ovr/standard, multi-class: ovr if feasible)
```

- Use `classification_report` for the detailed per-class view.
- Rank models by **F1-score** (primary), accuracy as tiebreak — but the comparison
  table shows all metrics.
- **Cross-validation (bonus):** offer an option to report mean ± std CV score
  (`cross_val_score`, cv=5) alongside the holdout metrics.

---

## 10. Visualization (`src/visualize.py`)

Matplotlib/seaborn figures (returned as Figure objects so the app can
`st.pyplot` them, and optionally saved to `outputs/`):

1. **Target distribution** of the loaded dataset.
2. **Metric comparison bar chart** (accuracy / precision / recall / F1 per model).
3. **Confusion matrix** heatmap per model.
4. **ROC curves** (all models on one axis) — binary targets (bonus).
5. **Feature importance** for tree-based / boosting models, or coefficients for
   linear models, or permutation importance fallback (bonus).

All figures: clear titles, axis labels, readable size.

---

## 11. Web Application (`app.py`, Streamlit) — core deliverable

Single-page app with a **sidebar** for navigation/config and a main area with
**tabs or sections**. Use `st.session_state` to keep loaded data and trained
models across interactions, and `@st.cache_data` / `@st.cache_resource` to avoid
recomputation.

### Section A — Data
- `st.file_uploader` to upload a CSV, **or** a button/checkbox to "Use sample
  Heart Disease dataset".
- Show a preview (`st.dataframe(df.head())`), shape, and column dtypes.
- `st.selectbox` to choose the **target column** (default `target` for the sample).
- Show the **target class distribution** chart and basic missing-value summary.

### Section B — Preprocess & Train
- Show detected numeric vs. categorical columns (let the user override if easy).
- Controls: test-size slider, "scale numeric features" toggle, multiselect of
  **which models to train** (default = all five), optional "tune hyperparameters"
  and "run cross-validation" toggles (bonus).
- A **"Train models"** button. On click: run `trainer.train_and_compare(...)`,
  store results in `st.session_state`, and show a spinner/progress.

### Section C — Results & Comparison
- **Comparison table** of all metrics per model (`st.dataframe`), best model
  highlighted.
- **Metric bar chart**, **confusion matrices** (one per model, e.g. in columns or
  an expander), and **ROC curves** (binary) — bonus.
- **Feature importance** of the best model (bonus).

### Section D — Real-time Prediction
- `st.selectbox` to choose one **trained model**.
- **Dynamic input form** built from the dataset's feature schema:
  - numeric feature → `st.number_input` (default = column mean/median, sensible
    min/max),
  - categorical feature → `st.selectbox` of observed categories.
- A **"Predict"** button → build a one-row DataFrame, run the chosen pipeline's
  `predict` + `predict_proba`, and display:
  - the predicted **class label** (mapped back to the original label),
  - the **probability/confidence** per class (e.g. `st.metric` + a bar),
  - optionally which features pushed the prediction (bonus).

UI quality: friendly headings, short helper text, no raw tracebacks shown to the
user (catch errors and show `st.error` with a readable message).

---

## 12. Model Saving (bonus, but recommended)

- After training, `joblib.dump` each fitted pipeline to `models/<slug>.pkl`.
- Save a small `models/metadata.json` with: target column, target label mapping,
  feature schema (names, types, categories, numeric ranges) so the Predict page
  can rebuild the input form even after a page refresh / app restart.
- The Predict page should be able to **load a saved model** and predict without
  retraining.

---

## 13. Coding Quality

- Clean, modular, commented, reproducible (`random_state=42` everywhere).
- **No Streamlit imports inside `src/`** — keep ML logic UI-agnostic.
- No hard-coded absolute paths (derive from the project root).
- No data leakage (preprocessing fit on train only, inside pipelines).
- Robust to: missing folders, no internet (use cached/sample), odd CSVs (mixed
  types, missing values), and multi-class targets.
- Handle the "model not yet trained" state gracefully in the UI.

---

## 14. Report (`reports/report.md` → `reports/report.pdf`)

A concise report (aim ~5–8 pages with screenshots). Sections:

```text
Title page (Student name/ID, Course = AI Practical, Instructor, Date)
Abstract
1. Introduction (problem, why a web ML app)
2. Dataset description (default Heart Disease + generic upload)
3. Preprocessing (missing values, encoding, normalization, split)
4. Models (the five, why each, key settings)
5. Evaluation metrics (accuracy, precision, recall, F1, confusion matrix, ROC)
6. Results & comparison (table + charts + best model)
7. Web application (architecture, screenshots of each section)
8. Bonus features implemented (tuning, CV, feature importance, ROC, model saving)
9. Conclusion & future work
```

Provide a PDF export path (e.g. `xhtml2pdf` or `markdown`+a PDF engine), but the
PDF is secondary to a working app.

Also capture **screenshots** of: Data section, Results/comparison, and a
Prediction result → save under `screenshots/` for the deliverable.

---

## 15. README (`README.md`)

Must include: project title, short description, the five models, dataset note
(default Heart Disease + upload any CSV), how to install, how to run
(`streamlit run app.py`), a feature list, screenshots, and the bonus features
implemented.

---

## 16. Implementation Flow (build in this order)

```text
Step 1  - Project setup: folders, requirements.txt, .gitignore, venv.
Step 2  - src/data_loader.py: download/cache Heart Disease + read uploaded CSV.
Step 3  - src/preprocessing.py: generic ColumnTransformer pipeline + split.
Step 4  - src/models.py: the five model factories (+ light param grids).
Step 5  - src/evaluate.py: metrics, confusion matrix, ROC helpers.
Step 6  - src/trainer.py: train + evaluate + compare + save models.
Step 7  - src/visualize.py: comparison/confusion/ROC/importance figures.
Step 8  - app.py: Streamlit UI (Data → Train → Results → Predict).
Step 9  - Verify end-to-end: `streamlit run app.py`, train all 5, predict.
Step 10 - Bonus: tuning, cross-validation, feature importance, model saving.
Step 11 - README + report draft + screenshots.
```

First make the **app run end-to-end** with the sample dataset and all five models
training and predicting. Then add bonus features, then write the report.

---

## 17. Acceptance Checklist

### Data & Preprocessing
- [ ] App loads the bundled Heart Disease dataset with one click.
- [ ] App accepts an uploaded CSV and lets the user pick the target column.
- [ ] Missing values handled; categorical encoded; numeric normalized.
- [ ] Stratified train/test split; preprocessing fit on train only.

### Models
- [ ] Naive Bayes implemented.
- [ ] Decision Tree implemented.
- [ ] Random Forest implemented.
- [ ] XGBoost implemented.
- [ ] SVM implemented.
- [ ] All five train and predict without error on the sample dataset.

### Evaluation
- [ ] Accuracy, precision, recall, F1 computed for every model.
- [ ] Confusion matrix shown for every model.
- [ ] Model comparison table + chart.
- [ ] ROC curve shown (bonus).

### Web App
- [ ] Upload or select dataset.
- [ ] Select ML model.
- [ ] Train model(s) from the UI.
- [ ] Input features for prediction (dynamic form).
- [ ] Display prediction + confidence and model performance.
- [ ] No raw tracebacks surfaced to the user.

### Bonus (any/all)
- [ ] Hyperparameter tuning.
- [ ] Cross-validation.
- [ ] Feature importance.
- [ ] Model saving / loading.
- [ ] Deployment notes.

### Deliverables
- [ ] `streamlit run app.py` works end-to-end.
- [ ] README with run instructions.
- [ ] requirements.txt.
- [ ] Report (PDF).
- [ ] Screenshots of the app.
- [ ] (Separately) short video + live presentation prepared.

---

## 18. Final Instruction to the Implementing Agent

Implement this project exactly according to this `agent.md`.

First, get the **Streamlit app running end-to-end** with the bundled Heart Disease
dataset: all five models train, the comparison renders, and the prediction form
returns a real-time result. Then add the bonus features, screenshots, README and
report.

Keep ML logic in `src/` (UI-agnostic) and the Streamlit code in `app.py`. The
result must be a clean, reproducible, individually-submittable practical project
that clearly satisfies every requirement in the AI Practical brief.
