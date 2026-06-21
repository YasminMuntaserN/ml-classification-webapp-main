"""Evaluation metrics and ROC helpers — pure numpy/sklearn, no UI code."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute the core classification metrics for one model.

    Precision/recall/F1 use ``average="weighted"`` and ``zero_division=0`` so
    they are well-defined for both binary and multi-class targets and never
    raise on degenerate folds. ``roc_auc`` is added when probabilities are
    available (binary: standard; multi-class: one-vs-rest weighted).
    """
    metrics: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
    }

    auc = _safe_roc_auc(y_true, y_proba)
    if auc is not None:
        metrics["roc_auc"] = auc

    return metrics


def _safe_roc_auc(
    y_true: np.ndarray,
    y_proba: np.ndarray | None,
) -> float | None:
    """Return ROC-AUC if computable, else ``None`` (never raises)."""
    if y_proba is None:
        return None

    classes = np.unique(y_true)
    n_classes = len(classes)
    try:
        if n_classes < 2:
            return None
        if n_classes == 2:
            # Use the positive-class probability column.
            proba = y_proba[:, 1] if y_proba.ndim == 2 else y_proba
            return float(roc_auc_score(y_true, proba))
        return float(
            roc_auc_score(
                y_true, y_proba, multi_class="ovr", average="weighted"
            )
        )
    except Exception:  # noqa: BLE001 — AUC is a bonus; degrade gracefully
        return None


def get_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Confusion matrix as a numpy array (rows = true, cols = predicted)."""
    labels = np.unique(np.concatenate([np.unique(y_true), np.unique(y_pred)]))
    return confusion_matrix(y_true, y_pred, labels=labels)


def get_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: list[str] | None = None,
) -> str:
    """Detailed per-class precision/recall/F1 report as text."""
    return classification_report(
        y_true, y_pred, target_names=target_names, zero_division=0
    )


def binary_roc_points(
    y_true: np.ndarray,
    y_proba: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """For binary targets, return ``(fpr, tpr, auc)`` for plotting.

    Returns ``None`` when the target is not binary or probabilities are missing.
    """
    if y_proba is None:
        return None
    classes = np.unique(y_true)
    if len(classes) != 2:
        return None
    proba = y_proba[:, 1] if y_proba.ndim == 2 else y_proba
    try:
        fpr, tpr, _ = roc_curve(y_true, proba)
        auc = float(roc_auc_score(y_true, proba))
        return fpr, tpr, auc
    except Exception:  # noqa: BLE001
        return None
