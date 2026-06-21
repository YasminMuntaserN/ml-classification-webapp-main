"""The five required model factories and light hyper-parameter grids.

A *registry* maps each display name to a zero-argument builder returning a fresh,
unfitted estimator. The trainer wraps each estimator together with the
preprocessor in a single ``Pipeline`` so preprocessing is fit per-model without
leakage.
"""

from __future__ import annotations

from typing import Callable

from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from . import config

# XGBoost is an external dependency that is explicitly required by the brief.
from xgboost import XGBClassifier


# --------------------------------------------------------------------------- #
# Model factories
# --------------------------------------------------------------------------- #
def _naive_bayes():
    # Operates on the dense, scaled, one-hot matrix from the preprocessor.
    return GaussianNB()


def _decision_tree():
    return DecisionTreeClassifier(
        max_depth=6,
        min_samples_leaf=10,
        random_state=config.RANDOM_STATE,
    )


def _random_forest():
    return RandomForestClassifier(
        n_estimators=300,
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
    )


def _xgboost():
    # `use_label_encoder` was removed in modern xgboost; targets are already
    # label-encoded to 0..n-1 upstream. eval_metric=logloss silences the warning
    # and works for both binary and (via softprob) multi-class.
    return XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="logloss",
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist",
    )


def _svm():
    # probability=True enables predict_proba (needed for ROC/AUC). Slower, but
    # fine for these dataset sizes.
    return SVC(
        kernel="rbf",
        probability=True,
        random_state=config.RANDOM_STATE,
    )


MODEL_REGISTRY: dict[str, Callable[[], object]] = {
    "Naive Bayes": _naive_bayes,
    "Decision Tree": _decision_tree,
    "Random Forest": _random_forest,
    "XGBoost": _xgboost,
    "SVM": _svm,
}


def get_model_registry() -> dict[str, Callable[[], object]]:
    """Return the {display name -> builder} registry."""
    return dict(MODEL_REGISTRY)


def build_model(name: str):
    """Instantiate a fresh estimator by display name."""
    if name not in MODEL_REGISTRY:
        raise KeyError(
            f"Unknown model '{name}'. Available: {list(MODEL_REGISTRY)}"
        )
    return MODEL_REGISTRY[name]()


def available_models() -> list[str]:
    """Return the canonical list of model display names."""
    return list(config.MODEL_NAMES)


# --------------------------------------------------------------------------- #
# Hyper-parameter grids (bonus — used by GridSearchCV in the trainer)
# --------------------------------------------------------------------------- #
# Grids are keyed on the classifier step of the Pipeline, hence the
# ``classifier__`` prefix. Kept small so tuning stays fast for a demo.
PARAM_GRIDS: dict[str, dict[str, list]] = {
    "Decision Tree": {
        "classifier__max_depth": [3, 5, 8, None],
        "classifier__min_samples_leaf": [1, 5, 10],
    },
    "Random Forest": {
        "classifier__n_estimators": [200, 400],
        "classifier__max_depth": [None, 8, 16],
        "classifier__min_samples_leaf": [1, 2, 4],
    },
    "XGBoost": {
        "classifier__max_depth": [3, 4, 6],
        "classifier__learning_rate": [0.03, 0.05, 0.1],
        "classifier__n_estimators": [200, 400],
    },
    "SVM": {
        "classifier__C": [0.1, 1, 10],
        "classifier__gamma": ["scale", "auto"],
    },
}


def get_param_grid(name: str) -> dict[str, list]:
    """Return the (possibly empty) hyper-parameter grid for a model."""
    return PARAM_GRIDS.get(name, {})
