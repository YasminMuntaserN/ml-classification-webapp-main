"""Project-wide paths, constants and defaults.

Everything here is derived from the project root so the code works regardless of
the current working directory or where the repo is checked out. No hard-coded
absolute paths.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
# config.py lives in <root>/src/, so the project root is two parents up.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

DATA_DIR: Path = PROJECT_ROOT / "data"
MODELS_DIR: Path = PROJECT_ROOT / "models"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
SCREENSHOTS_DIR: Path = PROJECT_ROOT / "screenshots"

# Persisted metadata describing the last trained run (target mapping + schema).
METADATA_PATH: Path = MODELS_DIR / "metadata.json"

ALL_DIRS = (DATA_DIR, MODELS_DIR, OUTPUTS_DIR, REPORTS_DIR, SCREENSHOTS_DIR)


def ensure_dirs() -> None:
    """Create all project working directories if they do not already exist."""
    for directory in ALL_DIRS:
        directory.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
RANDOM_STATE: int = 42
DEFAULT_TEST_SIZE: float = 0.2

# --------------------------------------------------------------------------- #
# Default dataset — Heart Disease (UCI / Cleveland)
# --------------------------------------------------------------------------- #
HEART_DISEASE_URL: str = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)
HEART_DISEASE_CSV: Path = DATA_DIR / "heart_disease.csv"

# Column names to assign, in order (13 features + target). The raw file has no
# header row.
HEART_COLUMN_NAMES: list[str] = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "target",
]

# Human-friendly descriptions, handy for tooltips in the UI.
HEART_COLUMN_DESCRIPTIONS: dict[str, str] = {
    "age": "Age in years",
    "sex": "1 = male, 0 = female",
    "cp": "Chest pain type (1-4)",
    "trestbps": "Resting blood pressure (mm Hg)",
    "chol": "Serum cholesterol (mg/dl)",
    "fbs": "Fasting blood sugar > 120 mg/dl (1/0)",
    "restecg": "Resting electrocardiographic results (0-2)",
    "thalach": "Maximum heart rate achieved",
    "exang": "Exercise-induced angina (1/0)",
    "oldpeak": "ST depression induced by exercise",
    "slope": "Slope of the peak exercise ST segment (1-3)",
    "ca": "Number of major vessels (0-3) colored by fluoroscopy",
    "thal": "3 = normal, 6 = fixed defect, 7 = reversible defect",
    "target": "Diagnosis (0 = no disease, 1 = disease present)",
}

# The default target column name used by the sample dataset.
DEFAULT_TARGET: str = "target"

# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
# Canonical ordering / display names of the five required models.
MODEL_NAMES: list[str] = [
    "Naive Bayes",
    "Decision Tree",
    "Random Forest",
    "XGBoost",
    "SVM",
]

# A categorical column is treated as categorical if it is non-numeric, OR it is
# numeric but has at most this many unique values (e.g. 0/1 flags, small codes).
MAX_CATEGORICAL_CARDINALITY: int = 10
