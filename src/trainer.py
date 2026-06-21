"""Training orchestration: build, fit, evaluate, compare and persist models.

Everything here returns plain Python objects (dicts / DataFrames / fitted
pipelines) and is safe to call from the Streamlit app. No UI imports.
"""

from __future__ import annotations

import time
from datetime import datetime
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

import joblib

from . import config, evaluate, models, preprocessing
from .data_loader import infer_feature_types
from .utils import get_logger, save_json, slugify

logger = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _safe_n_splits(y: np.ndarray, desired: int = 5) -> int:
    """Largest CV fold count that keeps at least one sample per class per fold."""
    _, counts = np.unique(y, return_counts=True)
    return int(max(2, min(desired, counts.min())))


def _predict_proba(pipeline: Pipeline, X: pd.DataFrame) -> np.ndarray | None:
    """Return class probabilities if the estimator exposes them, else ``None``."""
    if hasattr(pipeline, "predict_proba"):
        try:
            return pipeline.predict_proba(X)
        except Exception:  # noqa: BLE001
            return None
    return None


def build_feature_schema(
    X: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> dict[str, dict]:
    """Describe every feature so the UI can build a dynamic input form.

    For numeric columns we record min/max/mean/median; for categorical columns
    we record the observed categories and the most frequent value (default).
    """
    schema: dict[str, dict] = {}
    for col in numeric_cols:
        series = pd.to_numeric(X[col], errors="coerce")
        schema[col] = {
            "type": "numeric",
            "min": float(np.nanmin(series.values)) if series.notna().any() else 0.0,
            "max": float(np.nanmax(series.values)) if series.notna().any() else 1.0,
            "mean": float(series.mean()) if series.notna().any() else 0.0,
            "median": float(series.median()) if series.notna().any() else 0.0,
        }
    for col in categorical_cols:
        values = X[col].dropna().unique().tolist()
        # Keep JSON-friendly, sorted-ish, stable ordering.
        try:
            values = sorted(values)
        except TypeError:
            values = list(values)
        mode = X[col].mode(dropna=True)
        schema[col] = {
            "type": "categorical",
            "categories": values,
            "default": (mode.iloc[0] if not mode.empty else (values[0] if values else "")),
        }
    return schema


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def train_and_compare(
    df: pd.DataFrame,
    target: str,
    selected_models: Iterable[str] | None = None,
    test_size: float = config.DEFAULT_TEST_SIZE,
    scale: bool = True,
    tune: bool = False,
    cross_validate: bool = False,
    save: bool = True,
    numeric_cols: list[str] | None = None,
    categorical_cols: list[str] | None = None,
    progress_callback=None,
) -> dict:
    """Train and evaluate the selected models on ``df``.

    Parameters
    ----------
    df:               full dataset (features + target).
    target:           name of the target column.
    selected_models:  subset of model display names; defaults to all five.
    test_size:        holdout fraction for the test split.
    scale:            whether to ``StandardScaler`` numeric features.
    tune:             run a small ``GridSearchCV`` per model (bonus).
    cross_validate:   also report mean ± std CV F1 on the training split (bonus).
    save:             persist fitted pipelines + metadata to ``models/``.
    numeric_cols,
    categorical_cols: optional explicit feature-type assignment (UI override).
                      When omitted, types are auto-inferred from dtypes.
    progress_callback: optional ``fn(done, total, model_name)`` for UI progress.

    Returns
    -------
    A results dict (see keys assembled at the bottom of this function).
    """
    if target not in df.columns:
        raise KeyError(f"Target column '{target}' not found in the dataset.")

    selected = list(selected_models) if selected_models else list(config.MODEL_NAMES)
    if not selected:
        raise ValueError("No models selected to train.")

    # ----- Build X / y -----------------------------------------------------
    X = df.drop(columns=[target]).copy()
    y_raw = df[target]

    # Drop rows with a missing target (cannot learn/score from them).
    valid = y_raw.notna()
    if not valid.all():
        X, y_raw = X[valid].copy(), y_raw[valid]

    target_enc = preprocessing.encode_target(y_raw)
    y = target_enc.y

    if numeric_cols is None or categorical_cols is None:
        numeric_cols, categorical_cols = infer_feature_types(df, target)
    else:
        # Validate caller-supplied overrides against the actual feature columns.
        feature_cols = [c for c in df.columns if c != target]
        numeric_cols = [c for c in numeric_cols if c in feature_cols]
        categorical_cols = [c for c in categorical_cols if c in feature_cols]
    if not numeric_cols and not categorical_cols:
        raise ValueError("No feature columns found besides the target.")

    is_binary = len(target_enc.classes) == 2

    # ----- Split -----------------------------------------------------------
    X_train, X_test, y_train, y_test = preprocessing.split_data(
        X, y, test_size=test_size
    )

    # ----- Train each model ------------------------------------------------
    results: dict[str, dict] = {}
    total = len(selected)

    for i, name in enumerate(selected):
        if progress_callback:
            progress_callback(i, total, name)
        logger.info("Training %s (%d/%d)...", name, i + 1, total)

        preprocessor = preprocessing.build_preprocessor(
            numeric_cols, categorical_cols, scale=scale
        )
        estimator = models.build_model(name)
        pipeline = Pipeline(
            [("preprocessor", preprocessor), ("classifier", estimator)]
        )

        best_params: dict | None = None
        t0 = time.perf_counter()

        if tune and models.get_param_grid(name):
            n_splits = _safe_n_splits(y_train, desired=3)
            search = GridSearchCV(
                pipeline,
                param_grid=models.get_param_grid(name),
                scoring="f1_weighted",
                cv=StratifiedKFold(n_splits=n_splits, shuffle=True,
                                   random_state=config.RANDOM_STATE),
                n_jobs=-1,
            )
            search.fit(X_train, y_train)
            pipeline = search.best_estimator_
            best_params = search.best_params_
        else:
            pipeline.fit(X_train, y_train)

        fit_time = time.perf_counter() - t0

        # ----- Evaluate on the holdout test set ----------------------------
        y_pred = pipeline.predict(X_test)
        y_proba = _predict_proba(pipeline, X_test)
        metrics = evaluate.compute_metrics(y_test, y_pred, y_proba)
        cm = evaluate.get_confusion_matrix(y_test, y_pred)

        cv_mean = cv_std = None
        if cross_validate:
            n_splits = _safe_n_splits(y_train, desired=5)
            cv_scores = cross_val_score(
                pipeline, X_train, y_train,
                cv=StratifiedKFold(n_splits=n_splits, shuffle=True,
                                   random_state=config.RANDOM_STATE),
                scoring="f1_weighted",
                n_jobs=-1,
            )
            cv_mean, cv_std = float(cv_scores.mean()), float(cv_scores.std())

        results[name] = {
            "pipeline": pipeline,
            "metrics": metrics,
            "confusion_matrix": cm,
            "y_pred": y_pred,
            "y_proba": y_proba,
            "fit_time": fit_time,
            "best_params": best_params,
            "cv_mean": cv_mean,
            "cv_std": cv_std,
        }

    if progress_callback:
        progress_callback(total, total, "")

    # ----- Comparison table + ranking -------------------------------------
    comparison = _build_comparison(results, cross_validate)
    best_model = comparison.iloc[0]["Model"] if not comparison.empty else None

    feature_schema = build_feature_schema(X, numeric_cols, categorical_cols)

    bundle = {
        "results": results,
        "comparison": comparison,
        "best_model": best_model,
        "X_test": X_test,
        "y_test": y_test,
        "target": target,
        "target_classes": target_enc.classes,
        "target_mapping": target_enc.mapping,
        "is_binary": is_binary,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "feature_schema": feature_schema,
        "scale": scale,
    }

    if save:
        _persist(bundle)

    return bundle


def _build_comparison(results: dict[str, dict], cross_validate: bool) -> pd.DataFrame:
    """Assemble a ranked comparison DataFrame (F1 first, accuracy tiebreak)."""
    rows = []
    for name, res in results.items():
        m = res["metrics"]
        row = {
            "Model": name,
            "Accuracy": m.get("accuracy"),
            "Precision": m.get("precision"),
            "Recall": m.get("recall"),
            "F1-Score": m.get("f1_score"),
            "ROC-AUC": m.get("roc_auc"),
            "Fit Time (s)": round(res["fit_time"], 3),
        }
        if cross_validate and res.get("cv_mean") is not None:
            row["CV F1 (mean)"] = res["cv_mean"]
            row["CV F1 (std)"] = res["cv_std"]
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values(
        by=["F1-Score", "Accuracy"], ascending=False
    ).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
def _persist(bundle: dict) -> None:
    """Save each fitted pipeline to ``models/<slug>.pkl`` plus a metadata file."""
    config.ensure_dirs()

    model_files: dict[str, str] = {}
    for name, res in bundle["results"].items():
        slug = slugify(name)
        path = config.MODELS_DIR / f"{slug}.pkl"
        joblib.dump(res["pipeline"], path)
        model_files[name] = path.name

    metadata = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "target": bundle["target"],
        "target_classes": [str(c) for c in bundle["target_classes"]],
        "target_mapping": {str(k): str(v) for k, v in bundle["target_mapping"].items()},
        "is_binary": bundle["is_binary"],
        "numeric_cols": bundle["numeric_cols"],
        "categorical_cols": bundle["categorical_cols"],
        "feature_schema": bundle["feature_schema"],
        "scale": bundle["scale"],
        "model_files": model_files,
        "metrics": {
            name: res["metrics"] for name, res in bundle["results"].items()
        },
        "best_model": bundle["best_model"],
    }
    save_json(metadata, config.METADATA_PATH)
    logger.info("Saved %d model(s) + metadata to %s",
                len(model_files), config.MODELS_DIR)


def load_saved_model(name: str):
    """Load a previously persisted pipeline by its display name."""
    slug = slugify(name)
    path = config.MODELS_DIR / f"{slug}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"No saved model at {path}. Train models first.")
    return joblib.load(path)


def predict_one(pipeline, input_row: dict, target_mapping: dict) -> dict:
    """Predict a single record and map the label back to its original value.

    Parameters
    ----------
    pipeline:        a fitted ``Pipeline``.
    input_row:       ``{feature_name: value}`` for one record.
    target_mapping:  ``{encoded_int: original_label}``.

    Returns a dict with the predicted label, encoded class, and per-class
    probabilities keyed by the original labels (when available).
    """
    X_one = pd.DataFrame([input_row])
    pred_encoded = int(pipeline.predict(X_one)[0])

    # Normalise the mapping keys to ints (they may arrive as strings from JSON).
    norm_map = {int(k): v for k, v in target_mapping.items()}
    pred_label = norm_map.get(pred_encoded, pred_encoded)

    proba_dict: dict[str, float] | None = None
    if hasattr(pipeline, "predict_proba"):
        try:
            proba = pipeline.predict_proba(X_one)[0]
            classes = pipeline.classes_
            proba_dict = {
                str(norm_map.get(int(c), c)): float(p)
                for c, p in zip(classes, proba)
            }
        except Exception:  # noqa: BLE001
            proba_dict = None

    return {
        "encoded": pred_encoded,
        "label": pred_label,
        "probabilities": proba_dict,
    }
