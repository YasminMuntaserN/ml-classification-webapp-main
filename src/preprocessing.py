"""Generic, leakage-free preprocessing.

The preprocessor is a scikit-learn ``ColumnTransformer`` that adapts to whatever
columns the loaded dataset has. It is always wrapped *inside* each model's
``Pipeline`` by the trainer, so it is fit only on training folds — never on the
test split — which prevents data leakage.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split

from . import config


# --------------------------------------------------------------------------- #
# Target encoding
# --------------------------------------------------------------------------- #
@dataclass
class TargetEncoding:
    """Result of encoding a target column.

    Attributes
    ----------
    y:        integer-encoded labels (0..n_classes-1), as a numpy array.
    classes:  the original class labels, ordered by encoded index.
    mapping:  ``{encoded_int: original_label}`` for display.
    encoder:  the fitted ``LabelEncoder`` (kept for completeness).
    """

    y: np.ndarray
    classes: list
    mapping: dict[int, object]
    encoder: LabelEncoder


def encode_target(y: pd.Series) -> TargetEncoding:
    """Label-encode a target column to contiguous integers ``0..n-1``.

    We always encode (even numeric targets) so that downstream estimators such
    as XGBoost, which require class labels ``0..n_classes-1``, work for binary,
    multi-class, string and non-contiguous numeric targets alike. The mapping
    back to the original labels is preserved for display.
    """
    encoder = LabelEncoder()
    encoded = encoder.fit_transform(y.astype(str) if y.dtype == object else y)
    classes = list(encoder.classes_)
    mapping = {int(i): cls for i, cls in enumerate(classes)}
    return TargetEncoding(
        y=encoded.astype(int),
        classes=classes,
        mapping=mapping,
        encoder=encoder,
    )


# --------------------------------------------------------------------------- #
# Feature preprocessor
# --------------------------------------------------------------------------- #
def build_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    scale: bool = True,
) -> ColumnTransformer:
    """Build a ``ColumnTransformer`` for numeric + categorical features.

    - Numeric: median imputation, then (optionally) ``StandardScaler``.
    - Categorical: most-frequent imputation, then one-hot encoding with
      ``handle_unknown="ignore"`` so unseen categories at predict time are
      tolerated.

    The output is dense (``sparse_output=False``) so models that need dense
    input — notably ``GaussianNB`` — work without an extra densify step.
    """
    numeric_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(numeric_steps)

    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    transformers: list[tuple[str, object, list[str]]] = []
    if numeric_cols:
        transformers.append(("num", numeric_pipeline, numeric_cols))
    if categorical_cols:
        transformers.append(("cat", categorical_pipeline, categorical_cols))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Return expanded feature names after one-hot encoding.

    Must be called on a *fitted* ``ColumnTransformer``. Used for feature
    importance plots.
    """
    try:
        return list(preprocessor.get_feature_names_out())
    except Exception:  # noqa: BLE001 — best-effort, importance plots can degrade
        return []


# --------------------------------------------------------------------------- #
# Train / test split
# --------------------------------------------------------------------------- #
def split_data(
    X: pd.DataFrame,
    y: np.ndarray,
    test_size: float = config.DEFAULT_TEST_SIZE,
    random_state: int = config.RANDOM_STATE,
):
    """Stratified train/test split, with a safe fallback.

    Stratification is used when every class has at least two samples; otherwise
    we split without stratifying (which would otherwise raise).
    """
    stratify = y
    _, counts = np.unique(y, return_counts=True)
    if counts.min() < 2:
        stratify = None

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )
