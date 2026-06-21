"""End-to-end backend smoke test (no Streamlit).

Run from the project root:

    python -m scripts.smoke_test          # or: python scripts/smoke_test.py

It loads the default Heart Disease dataset, trains all five models, prints the
ranked comparison table, saves a couple of figures to ``outputs/``, reloads a
persisted model, and makes a single real-time prediction. If this passes, the
ML backend is sound and the Streamlit app just needs to wire into it.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make ``src`` importable when run as a plain script (python scripts/smoke_test.py).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, trainer, visualize  # noqa: E402
from src.data_loader import load_default_dataset  # noqa: E402


def main() -> int:
    config.ensure_dirs()

    print("1) Loading default Heart Disease dataset...")
    df = load_default_dataset()
    print(f"   shape={df.shape}, target distribution:\n"
          f"{df['target'].value_counts().to_string()}\n")

    print("2) Training all five models (with cross-validation)...")
    bundle = trainer.train_and_compare(
        df,
        target="target",
        selected_models=config.MODEL_NAMES,
        cross_validate=True,
        save=True,
    )

    print("\n3) Ranked comparison:")
    print(bundle["comparison"].to_string(index=False))
    print(f"\n   Best model: {bundle['best_model']}")

    print("\n4) Saving example figures to outputs/...")
    fig_cmp = visualize.plot_metric_comparison(bundle["comparison"])
    fig_cmp.savefig(config.OUTPUTS_DIR / "metric_comparison.png", dpi=120)
    roc = visualize.plot_roc_curves(bundle["results"], bundle["y_test"])
    if roc is not None:
        roc.savefig(config.OUTPUTS_DIR / "roc_curves.png", dpi=120)
        print("   wrote metric_comparison.png and roc_curves.png")

    print("\n5) Reloading the best model from disk and predicting one record...")
    pipeline = trainer.load_saved_model(bundle["best_model"])
    schema = bundle["feature_schema"]
    sample = {}
    for col, spec in schema.items():
        sample[col] = spec["median"] if spec["type"] == "numeric" else spec["default"]
    result = trainer.predict_one(pipeline, sample, bundle["target_mapping"])
    print(f"   input  = {sample}")
    print(f"   predicted label = {result['label']}")
    print(f"   probabilities   = {result['probabilities']}")

    print("\n=== SMOKE TEST PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
