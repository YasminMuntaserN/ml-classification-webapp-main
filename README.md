# Interactive Machine Learning Classification System

A web-based machine-learning application that lets you **load a dataset, train and
compare five classification models, and make real-time predictions** — all from
your browser. Built with [Streamlit](https://streamlit.io/) for the course
**Smart Pattern Recognition Systems — Practical**.

![Results & comparison](screenshots/02_results.png)

---

## ✨ What it does

1. **Load data** — upload any tabular CSV, or load the bundled **Heart Disease**
   sample with one click.
2. **Pick a target & auto-detect feature types** — numeric vs. categorical is
   inferred automatically (and editable).
3. **Train & compare five models** on the same split.
4. **Evaluate** with accuracy, precision, recall, F1-score, confusion matrices
   and ROC curves.
5. **Predict** — fill in a dynamic form and get a class prediction with
   per-class probabilities.

## 🤖 The five models

| Model | Library | Notes |
|-------|---------|-------|
| Naive Bayes | scikit-learn `GaussianNB` | Fast baseline on the scaled matrix |
| Decision Tree | scikit-learn `DecisionTreeClassifier` | `max_depth=6`, `min_samples_leaf=10` |
| Random Forest | scikit-learn `RandomForestClassifier` | 300 trees |
| XGBoost | `xgboost.XGBClassifier` | 300 trees, depth 4, lr 0.05 |
| SVM | scikit-learn `SVC` | RBF kernel, `probability=True` for ROC |

## 📊 Dataset

- **Default (bundled):** UCI / Cleveland **Heart Disease** — predict the presence
  of heart disease (binary). 303 rows, 13 features. Downloaded and cached
  automatically on first run, with the target binarised (`>0 → 1`).
- **Bring your own:** the app accepts **any CSV**. You choose the target column;
  it handles missing values, encodes categoricals, scales numerics, and supports
  **binary or multi-class** targets. (Kaggle datasets such as `heart.csv`, Heart
  Failure, Titanic, Pima Diabetes, Telco Churn all work via upload.)

---

## 🚀 Installation & run

> Requires **Python 3.10–3.12** (tested on 3.12). XGBoost installs cleanly via
> pip wheels on Windows/Linux/macOS.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

Then open the URL Streamlit prints (default <http://localhost:8501>).

### Verify the ML backend without the UI

```bash
python -m scripts.smoke_test
```

This trains all five models on the Heart Disease dataset, prints the ranked
comparison, saves figures to `outputs/`, and makes a sample prediction.

### Regenerate the screenshots (optional)

```bash
pip install playwright          # uses your installed Google Chrome
python -m scripts.capture_screenshots
```

---

## 🖥️ The interface

The app has four tabs, driven by a status sidebar:

| Tab | What you do |
|-----|-------------|
| **📁 Data** | Upload / load sample, preview, choose target, see class distribution |
| **⚙️ Train** | Adjust feature types, test size, scaling, pick models, tuning/CV toggles, **Train** |
| **📊 Results** | Ranked comparison table (best highlighted), metric chart, ROC, confusion matrices, feature importance |
| **🔮 Predict** | Choose a model, fill the dynamic form, get a prediction + probabilities |

<table>
<tr>
<td><img src="screenshots/01_data.png" width="420"/></td>
<td><img src="screenshots/03_prediction.png" width="420"/></td>
</tr>
<tr>
<td align="center"><em>Data tab</em></td>
<td align="center"><em>Real-time prediction</em></td>
</tr>
</table>

---

## 🧱 Project structure

```text
ml-classification-webapp/
├── app.py                  # Streamlit UI (thin; calls into src/)
├── requirements.txt
├── data/heart_disease.csv  # auto-created cache of the default dataset
├── src/                    # UI-agnostic ML logic (no Streamlit imports)
│   ├── config.py           # paths, constants, model names
│   ├── data_loader.py      # download/cache default + read uploaded CSV
│   ├── preprocessing.py    # impute/encode/scale ColumnTransformer + split
│   ├── models.py           # the 5 model factories + param grids
│   ├── evaluate.py         # metrics, confusion matrix, ROC helpers
│   ├── trainer.py          # train + evaluate + compare + persist
│   ├── visualize.py        # comparison/confusion/ROC/importance figures
│   └── utils.py            # logging, slugify, JSON IO
├── scripts/
│   ├── smoke_test.py       # end-to-end backend check
│   └── capture_screenshots.py
├── models/                 # saved pipelines + metadata.json (git-ignored)
├── outputs/                # exported figures (git-ignored)
├── reports/                # report.md / report.pdf
└── screenshots/
```

The ML logic lives entirely in `src/` and contains **no Streamlit imports**, so it
is reproducible and testable on its own. `app.py` only handles presentation.

---

## 🎁 Bonus features implemented

- ✅ **Hyperparameter tuning** — `GridSearchCV` with small per-model grids (toggle).
- ✅ **Cross-validation** — 5-fold mean ± std F1 reported alongside the holdout (toggle).
- ✅ **Feature importance** — impurity / coefficient / permutation fallback.
- ✅ **ROC curves** — all models on one axis (binary targets).
- ✅ **Model saving / loading** — each fitted pipeline + a `metadata.json` schema
  is persisted to `models/`, so the Predict tab works after a restart without
  retraining.

### Deployment notes

The app is a standard Streamlit script and deploys as-is to **Streamlit Community
Cloud** (point it at `app.py` with this `requirements.txt`). It also runs in any
container with `streamlit run app.py` exposed on the platform's port, e.g.:

```bash
streamlit run app.py --server.port $PORT --server.address 0.0.0.0
```

---

## 🔁 Reproducibility

`random_state=42` is used throughout (splits, models, CV). Preprocessing is fit
**inside each model's pipeline on the training split only**, so there is no data
leakage between train and test.
