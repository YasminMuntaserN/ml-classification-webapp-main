"""Interactive Machine Learning Classification System — core ML package.

This package contains all UI-agnostic machine-learning logic:

- ``config``         project paths, constants and the model registry config
- ``utils``          logging, slugify and small IO helpers
- ``data_loader``    download/cache the default dataset and read uploaded CSVs
- ``preprocessing``  generic impute/encode/scale pipeline + train/test split
- ``models``         the five model factories (+ light hyper-parameter grids)
- ``evaluate``       metrics, confusion matrix and ROC helpers
- ``trainer``        orchestrates train + evaluate + compare + persist
- ``visualize``      matplotlib/seaborn figures for the app

No module in this package imports Streamlit. The Streamlit app (``app.py``)
imports from here, never the other way around.
"""

__all__ = [
    "config",
    "utils",
    "data_loader",
    "preprocessing",
    "models",
    "evaluate",
    "trainer",
    "visualize",
]
