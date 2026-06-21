# Interactive Machine Learning Classification System using Multiple Models

<table class="meta">
<tr><td class="k" width="130">Course</td><td>Smart Pattern Recognition Systems — Practical</td></tr>
<tr><td class="k" width="130">Assignment</td><td>Machine Learning Classification Web App</td></tr>
<tr><td class="k" width="130">Student name</td><td>Yasmin Muntaser Nassar</td></tr>
<tr><td class="k" width="130">Student ID</td><td>120220221</td></tr>
<tr><td class="k" width="130">Instructor</td><td>Nadeem Zaidkilani</td></tr>
<tr><td class="k" width="130">Date</td><td>20 June 2026</td></tr>
<tr><td class="k" width="130">Due date</td><td>25 June 2026</td></tr>
</table>

---

## Abstract

This project delivers a complete, browser-based machine-learning application that
trains and compares **five supervised classification models** — Naive Bayes,
Decision Tree, Random Forest, XGBoost and SVM — on the same dataset, evaluates
them with standard metrics, and serves **real-time predictions** through an
interactive form. The app ships with the UCI *Heart Disease* dataset as a
one-click demo but works on **any uploaded CSV**, automatically handling missing
values, categorical encoding, feature scaling and a stratified train/test split.
On the default dataset, **XGBoost** and **SVM** achieve the best holdout
performance (F1 ≈ 0.885, ROC-AUC ≈ 0.95–0.96). The system is built with a clean
separation between a UI-agnostic ML core (`src/`) and a thin Streamlit front end
(`app.py`).

---

## 1. Introduction

Many machine-learning experiments live in notebooks that are hard for
non-specialists to run or interpret. The goal of this assignment is to package a
full classification workflow — data loading, preprocessing, multi-model training,
evaluation and prediction — behind a **friendly web interface** so a user can
explore models and obtain predictions without writing code.

The application lets the user upload a tabular dataset (or use a bundled sample),
choose what to predict, train five models at once, **compare them side by side**,
and then feed in new feature values to get a prediction with a confidence score.

## 2. Dataset

### 2.1 Default — UCI Heart Disease (Cleveland)

The bundled dataset predicts the **presence of heart disease** in a patient
(binary classification).

| Property | Value |
|---|---|
| Rows | 303 |
| Features | 13 (+ target) |
| Target | `target` — 0 = no disease, 1 = disease present |
| Missing | `ca` and `thal` contain `?` (→ NaN) |

The loader downloads the raw file from the UCI repository on first run, assigns
the canonical column names, replaces `?` with `NaN`, **binarises** the target
(`value > 0 → 1`), and caches a clean copy to `data/heart_disease.csv`. If there
is no internet *and* no cache, it fails with a clear message rather than crashing.

### 2.2 Generic dataset support

The app is **not** hard-coded to Heart Disease. Any CSV can be uploaded; the user
picks the target column from a dropdown, feature types are auto-detected, and the
pipeline adapts. Both **binary and multi-class** targets are supported (ROC curves
are shown for binary targets).

## 3. Preprocessing

Preprocessing is a single scikit-learn `ColumnTransformer` that is fit **inside
each model's `Pipeline`, on the training split only**, which guarantees there is
no data leakage from the test set.

| Step | Numeric features | Categorical features |
|---|---|---|
| Missing values | median imputation | most-frequent imputation |
| Encoding | — | one-hot (`handle_unknown="ignore"`) |
| Scaling | `StandardScaler` (toggle) | — |

- **Target encoding:** the target is label-encoded to contiguous integers
  `0…n-1` (required by XGBoost), with a mapping kept so predictions display the
  original labels.
- **Feature-type detection:** non-numeric columns, and numeric columns with very
  low cardinality (e.g. 0/1 flags, the `cp`/`thal` codes), are treated as
  categorical; the user can override this in the UI.
- **Split:** `train_test_split(test_size=0.2, random_state=42, stratify=y)`, with
  a safe fallback to non-stratified when a class is too small.

## 4. Models

Each model is wrapped in `Pipeline(preprocessor, classifier)` so preprocessing is
re-fit per model and per CV fold.

| Model | Key settings | Why |
|---|---|---|
| **Naive Bayes** | `GaussianNB` | Fast probabilistic baseline |
| **Decision Tree** | `max_depth=6`, `min_samples_leaf=10` | Interpretable, non-linear |
| **Random Forest** | `n_estimators=300` | Strong bagged ensemble, importances |
| **XGBoost** | 300 trees, depth 4, lr 0.05, subsample/colsample 0.9 | Gradient boosting, usually top performer |
| **SVM** | RBF kernel, `probability=True` | Strong margins on scaled data; probabilities enable ROC |

Light hyper-parameter grids are defined for Decision Tree, Random Forest, XGBoost
and SVM for the optional tuning step.

## 5. Evaluation metrics

For every model the app computes, on the holdout test set:

- **Accuracy**
- **Precision**, **Recall**, **F1-score** (`average="weighted"`, `zero_division=0`
  so they are well-defined for binary and multi-class)
- **Confusion matrix**
- **ROC-AUC** (binary: standard; multi-class: one-vs-rest, weighted)

Models are ranked by **F1-score** (accuracy breaks ties). An optional **5-fold
cross-validation** reports mean ± std F1 on the training split alongside the
holdout numbers.

## 6. Results & comparison

Results on the default Heart Disease dataset (20% stratified holdout,
`random_state=42`, numeric scaling on):

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| **XGBoost** | 0.885 | 0.890 | 0.885 | **0.885** | 0.947 |
| **SVM** | 0.885 | 0.890 | 0.885 | **0.885** | 0.964 |
| Random Forest | 0.869 | 0.877 | 0.869 | 0.869 | 0.944 |
| Decision Tree | 0.869 | 0.869 | 0.869 | 0.869 | 0.864 |
| Naive Bayes | 0.721 | 0.761 | 0.721 | 0.716 | 0.827 |

**XGBoost** is selected as the best model by F1-score (with SVM tied and slightly
higher AUC). The ensemble/boosting and margin-based models clearly outperform the
Gaussian Naive Bayes baseline on this data.

![Metric comparison](../outputs/metric_comparison.png)

![ROC curves](../outputs/roc_curves.png)

Feature-importance analysis of the best model highlights `thal`, `cp` (chest-pain
type), `ca` (number of major vessels) and `oldpeak` as the most influential
predictors — consistent with clinical intuition for heart-disease risk.

## 7. Web application

### Architecture

```text
Browser ── app.py (Streamlit UI) ──► src/ (pure ML)
                                       ├─ data_loader   load / cache / infer types
                                       ├─ preprocessing ColumnTransformer + split
                                       ├─ models        5 estimators + grids
                                       ├─ trainer       fit · evaluate · compare · save
                                       ├─ evaluate      metrics / ROC
                                       └─ visualize     figures
```

The UI is organised into four tabs (Data → Train → Results → Predict) with a
status sidebar. `st.session_state` keeps the loaded data and trained models across
interactions, and trained pipelines are persisted to `models/` so the **Predict**
tab works even after the app restarts.

### Screenshots

**Data tab** — load a dataset, preview it, choose the target:

![Data tab](../screenshots/01_data.png)

**Results & comparison** — ranked table (best highlighted), charts, ROC,
confusion matrices and feature importance:

![Results](../screenshots/02_results.png)

**Real-time prediction** — dynamic form → predicted class + probabilities:

![Prediction](../screenshots/03_prediction.png)

## 8. Bonus features implemented

| Bonus | Status | How |
|---|---|---|
| Hyperparameter tuning | ✅ | `GridSearchCV` with small grids (UI toggle) |
| Cross-validation | ✅ | 5-fold mean ± std F1 (UI toggle) |
| Feature importance | ✅ | impurity / `|coef|` / permutation fallback |
| ROC curve | ✅ | all models overlaid (binary targets) |
| Model saving / loading | ✅ | `joblib` pipelines + `metadata.json` schema |
| Deployment notes | ✅ | Streamlit Community Cloud / container (see README) |

## 9. Conclusion & future work

The project meets every functional requirement of the brief: it loads data (sample
or upload), preprocesses generically, trains and compares the five required
models, evaluates them with the full metric suite, and serves real-time
predictions through a clean web UI — plus all of the listed bonus features.

**Future work:** add SHAP-based local explanations on the Predict tab, support
regression targets, allow downloading the trained model and a PDF results report
from the UI, and add automated tests around the preprocessing pipeline.
