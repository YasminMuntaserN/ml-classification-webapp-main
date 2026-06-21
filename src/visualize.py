"""Matplotlib/seaborn figure builders.

Each function returns a ``matplotlib.figure.Figure`` so the Streamlit app can
render it with ``st.pyplot`` (and the smoke test / scripts can save it). The
``Agg`` backend is selected so figures build in headless environments; this is
fully compatible with Streamlit's ``st.pyplot``.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless-safe; Streamlit renders Agg figures fine

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from . import evaluate
from .preprocessing import get_feature_names

sns.set_theme(style="whitegrid")

_METRIC_COLUMNS = ["Accuracy", "Precision", "Recall", "F1-Score"]


def plot_target_distribution(df: pd.DataFrame, target: str):
    """Bar chart of class counts for the target column."""
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df[target].value_counts(dropna=False).sort_index()
    sns.barplot(x=counts.index.astype(str), y=counts.values, ax=ax,
                palette="viridis", hue=counts.index.astype(str), legend=False)
    ax.set_title(f"Target distribution — '{target}'")
    ax.set_xlabel(target)
    ax.set_ylabel("Count")
    for i, v in enumerate(counts.values):
        ax.text(i, v, str(int(v)), ha="center", va="bottom")
    fig.tight_layout()
    return fig


def plot_metric_comparison(comparison: pd.DataFrame):
    """Grouped bar chart comparing core metrics across models."""
    metrics = [m for m in _METRIC_COLUMNS if m in comparison.columns]
    melted = comparison.melt(
        id_vars="Model", value_vars=metrics,
        var_name="Metric", value_name="Score",
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=melted, x="Model", y="Score", hue="Metric", ax=ax)
    ax.set_title("Model comparison — core metrics")
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("")
    ax.legend(title="Metric", bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    fig.tight_layout()
    return fig


def plot_confusion_matrix(cm: np.ndarray, class_labels: list[str], title: str):
    """Annotated heatmap of a confusion matrix."""
    fig, ax = plt.subplots(figsize=(4.5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=class_labels, yticklabels=class_labels, ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    return fig


def plot_roc_curves(results: dict, y_test: np.ndarray):
    """Overlay ROC curves for every model on a single axis (binary targets).

    Returns ``None`` if the target is not binary (no curve makes sense).
    """
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    plotted = False
    for name, res in results.items():
        points = evaluate.binary_roc_points(y_test, res.get("y_proba"))
        if points is None:
            continue
        fpr, tpr, auc = points
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")
        plotted = True

    if not plotted:
        plt.close(fig)
        return None

    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Chance")
    ax.set_title("ROC curves")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def plot_feature_importance(pipeline, X_test=None, y_test=None, top_n: int = 15):
    """Feature-importance figure for a fitted pipeline.

    Strategy, in order of preference:
    1. native ``feature_importances_`` (trees / boosting),
    2. absolute ``coef_`` (linear models),
    3. permutation importance fallback (needs ``X_test``/``y_test``).

    Returns ``None`` if importance cannot be computed.
    """
    classifier = pipeline.named_steps.get("classifier")
    preprocessor = pipeline.named_steps.get("preprocessor")
    feat_names = get_feature_names(preprocessor)

    importances = None
    title = "Feature importance"

    if hasattr(classifier, "feature_importances_"):
        importances = np.asarray(classifier.feature_importances_)
        title = "Feature importance (impurity-based)"
    elif hasattr(classifier, "coef_"):
        coef = np.asarray(classifier.coef_)
        importances = np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)
        title = "Feature importance (|coefficient|)"
    elif X_test is not None and y_test is not None:
        try:
            from sklearn.inspection import permutation_importance

            result = permutation_importance(
                pipeline, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1
            )
            importances = result.importances_mean
            # Permutation importance is over the *original* input columns.
            feat_names = list(X_test.columns)
            title = "Feature importance (permutation)"
        except Exception:  # noqa: BLE001
            return None

    if importances is None:
        return None

    if not feat_names or len(feat_names) != len(importances):
        feat_names = [f"f{i}" for i in range(len(importances))]

    order = np.argsort(importances)[::-1][:top_n]
    names = [feat_names[i] for i in order]
    values = importances[order]

    fig, ax = plt.subplots(figsize=(7, max(3, 0.4 * len(names) + 1)))
    sns.barplot(x=values, y=names, ax=ax, palette="rocket",
                hue=names, legend=False)
    ax.set_title(title)
    ax.set_xlabel("Importance")
    ax.set_ylabel("")
    fig.tight_layout()
    return fig
