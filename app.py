"""Interactive Machine Learning Classification System — Streamlit UI.

This file is intentionally "thin": it handles only presentation and user input
and delegates all machine-learning work to the UI-agnostic package in ``src/``.

Run with:

    streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src import config, trainer, visualize
from src.data_loader import (
    infer_feature_types,
    load_default_dataset,
    read_uploaded_csv,
)
from src.models import available_models
from src.utils import load_json

# --------------------------------------------------------------------------- #
# Page configuration
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="ML Classification System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

config.ensure_dirs()


# --------------------------------------------------------------------------- #
# Cached data helpers (UI-side only)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def _load_sample() -> pd.DataFrame:
    """Cache the bundled Heart Disease dataset across reruns."""
    return load_default_dataset()


@st.cache_data(show_spinner=False)
def _read_upload(file_bytes: bytes, sep: str) -> pd.DataFrame:
    """Cache an uploaded CSV keyed by its raw bytes + separator."""
    import io

    return read_uploaded_csv(io.BytesIO(file_bytes), sep=sep)


# --------------------------------------------------------------------------- #
# Session-state initialisation
# --------------------------------------------------------------------------- #
def _init_state() -> None:
    defaults = {
        "df": None,            # loaded DataFrame
        "source": None,        # description of where the data came from
        "target": None,        # chosen target column
        "bundle": None,        # results from trainer.train_and_compare
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


_init_state()


def _disk_metadata() -> dict | None:
    """Load persisted training metadata (lets Predict work after a restart)."""
    if config.METADATA_PATH.exists():
        try:
            return load_json(config.METADATA_PATH)
        except Exception:  # noqa: BLE001
            return None
    return None


# --------------------------------------------------------------------------- #
# Sidebar — global status & controls
# --------------------------------------------------------------------------- #
def render_sidebar() -> None:
    st.sidebar.title("🧠 ML Classification")
    st.sidebar.caption(
        "Train & compare five models, then predict in real time."
    )
    st.sidebar.divider()

    df = st.session_state.df
    st.sidebar.subheader("Status")
    st.sidebar.write("📁 Dataset:", "✅ loaded" if df is not None else "— none")
    if df is not None:
        st.sidebar.write(f"&nbsp;&nbsp;rows={df.shape[0]}, cols={df.shape[1]}",
                         unsafe_allow_html=True)
        st.sidebar.write("🎯 Target:", st.session_state.target or "—")

    if st.session_state.bundle is not None:
        st.sidebar.write("🤖 Models:", "✅ trained (this session)")
    elif _disk_metadata():
        st.sidebar.write("🤖 Models:", "✅ saved on disk")
        st.sidebar.caption("Reusable on the Predict tab without retraining.")
    else:
        st.sidebar.write("🤖 Models:", "— not trained")

    st.sidebar.divider()
    st.sidebar.subheader("Models")
    for name in available_models():
        st.sidebar.write(f"• {name}")

    st.sidebar.divider()
    if st.sidebar.button("🔄 Reset session", use_container_width=True):
        for key in ("df", "source", "target", "bundle"):
            st.session_state[key] = None
        st.cache_data.clear()
        st.rerun()


# --------------------------------------------------------------------------- #
# Tab A — Data
# --------------------------------------------------------------------------- #
def render_data_tab() -> None:
    st.header("1 · Load a dataset")
    st.write(
        "Upload your own CSV, or use the bundled **Heart Disease** sample to try "
        "the app immediately."
    )

    col_upload, col_sample = st.columns(2)

    with col_upload:
        st.subheader("Upload CSV")
        sep = st.selectbox(
            "Column separator",
            options=[",", ";", "\\t", "|"],
            index=0,
            help="Pick the separator your file uses.",
        )
        sep_value = "\t" if sep == "\\t" else sep
        uploaded = st.file_uploader("Choose a .csv file", type=["csv"])
        if uploaded is not None:
            try:
                df = _read_upload(uploaded.getvalue(), sep_value)
                st.session_state.df = df
                st.session_state.source = f"upload: {uploaded.name}"
                st.session_state.target = None
                st.session_state.bundle = None
                st.success(f"Loaded '{uploaded.name}' — {df.shape[0]} rows.")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not read that CSV: {exc}")

    with col_sample:
        st.subheader("Sample dataset")
        st.write("UCI **Heart Disease** (Cleveland) — 303 rows, binary target.")
        if st.button("Use sample Heart Disease dataset", type="primary",
                     use_container_width=True):
            try:
                df = _load_sample()
                st.session_state.df = df
                st.session_state.source = "sample: Heart Disease (UCI)"
                st.session_state.target = config.DEFAULT_TARGET
                st.session_state.bundle = None
                st.success(f"Loaded sample dataset — {df.shape[0]} rows.")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not load the sample dataset: {exc}")

    df = st.session_state.df
    if df is None:
        st.info("👆 Load a dataset to continue.")
        return

    st.divider()
    st.subheader("Preview")
    st.caption(f"Source — {st.session_state.source}")
    st.dataframe(df.head(10), use_container_width=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", df.shape[0])
    c2.metric("Columns", df.shape[1])
    c3.metric("Missing cells", int(df.isna().sum().sum()))

    # Target selection
    st.subheader("Target column")
    default_idx = (
        list(df.columns).index(st.session_state.target)
        if st.session_state.target in df.columns
        else (list(df.columns).index(config.DEFAULT_TARGET)
              if config.DEFAULT_TARGET in df.columns else len(df.columns) - 1)
    )
    target = st.selectbox(
        "Which column do you want to predict?",
        options=list(df.columns),
        index=default_idx,
    )
    if target != st.session_state.target:
        st.session_state.target = target
        st.session_state.bundle = None  # invalidate stale results

    # Column types + missing values
    with st.expander("Column types & missing values", expanded=False):
        info = pd.DataFrame({
            "dtype": df.dtypes.astype(str),
            "missing": df.isna().sum(),
            "unique": df.nunique(dropna=True),
        })
        st.dataframe(info, use_container_width=True)

    # Target distribution
    st.subheader("Target distribution")
    n_classes = df[target].nunique(dropna=True)
    if n_classes < 2:
        st.warning("The selected target has fewer than 2 classes — pick another.")
    elif n_classes > 20:
        st.warning(
            f"The selected target has {n_classes} unique values — it looks "
            "continuous. Classification needs a categorical target."
        )
    else:
        try:
            st.pyplot(visualize.plot_target_distribution(df, target))
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not plot the target distribution: {exc}")


# --------------------------------------------------------------------------- #
# Tab B — Train
# --------------------------------------------------------------------------- #
def render_train_tab() -> None:
    st.header("2 · Preprocess & train")
    df = st.session_state.df
    target = st.session_state.target

    if df is None or target is None:
        st.info("Load a dataset and choose a target on the **Data** tab first.")
        return

    feature_cols = [c for c in df.columns if c != target]
    auto_num, auto_cat = infer_feature_types(df, target)

    st.subheader("Feature types")
    st.caption(
        "Auto-detected from the data — adjust if a numeric code should be "
        "treated as a category (or vice-versa)."
    )
    categorical_cols = st.multiselect(
        "Categorical columns",
        options=feature_cols,
        default=auto_cat,
        help="Everything not selected here is treated as numeric.",
    )
    numeric_cols = [c for c in feature_cols if c not in categorical_cols]
    st.caption(f"➡️ {len(numeric_cols)} numeric · {len(categorical_cols)} categorical")

    st.divider()
    st.subheader("Training options")
    c1, c2 = st.columns(2)
    with c1:
        test_size = st.slider("Test set size", 0.1, 0.4, config.DEFAULT_TEST_SIZE,
                              step=0.05,
                              help="Fraction of data held out for evaluation.")
        scale = st.toggle("Scale numeric features (StandardScaler)", value=True)
    with c2:
        tune = st.toggle("Tune hyperparameters (GridSearchCV)", value=False,
                         help="Bonus — slower; searches a small grid per model.")
        cross_validate = st.toggle("Run cross-validation (5-fold)", value=False,
                                   help="Bonus — reports mean ± std CV F1.")

    selected_models = st.multiselect(
        "Models to train",
        options=available_models(),
        default=available_models(),
    )

    st.divider()
    if st.button("🚀 Train models", type="primary", use_container_width=True):
        if not selected_models:
            st.error("Select at least one model to train.")
            return
        if df[target].nunique(dropna=True) < 2:
            st.error("The target needs at least two classes to train a classifier.")
            return

        progress = st.progress(0.0, text="Starting…")

        def _cb(done: int, total: int, name: str) -> None:
            frac = done / max(total, 1)
            label = f"Training {name}… ({done}/{total})" if name else "Finalising…"
            progress.progress(min(frac, 1.0), text=label)

        try:
            with st.spinner("Training in progress…"):
                bundle = trainer.train_and_compare(
                    df,
                    target=target,
                    selected_models=selected_models,
                    test_size=test_size,
                    scale=scale,
                    tune=tune,
                    cross_validate=cross_validate,
                    numeric_cols=numeric_cols,
                    categorical_cols=categorical_cols,
                    save=True,
                    progress_callback=_cb,
                )
            progress.progress(1.0, text="Done!")
            st.session_state.bundle = bundle
            st.success(
                f"Trained {len(selected_models)} model(s). "
                f"Best so far: **{bundle['best_model']}**. "
                "See the **Results** tab."
            )
        except Exception as exc:  # noqa: BLE001
            st.error(f"Training failed: {exc}")


# --------------------------------------------------------------------------- #
# Tab C — Results
# --------------------------------------------------------------------------- #
def render_results_tab() -> None:
    st.header("3 · Results & comparison")
    bundle = st.session_state.bundle
    if bundle is None:
        st.info("Train some models on the **Train** tab to see results here.")
        return

    comparison = bundle["comparison"]
    best = bundle["best_model"]
    class_labels = [str(c) for c in bundle["target_classes"]]

    st.subheader("Comparison table")
    st.caption("Ranked by F1-score (accuracy breaks ties). Best model highlighted.")
    fmt = {c: "{:.3f}" for c in comparison.columns
           if c not in ("Model", "Fit Time (s)")}
    fmt["Fit Time (s)"] = "{:.3f}"

    def _highlight_best(row):
        color = "background-color: rgba(46, 204, 113, 0.25)"
        return [color if row["Model"] == best else "" for _ in row]

    st.dataframe(
        comparison.style.apply(_highlight_best, axis=1).format(fmt),
        use_container_width=True,
    )
    st.success(f"🏆 Best model by F1-score: **{best}**")

    st.divider()
    st.subheader("Metric comparison")
    st.pyplot(visualize.plot_metric_comparison(comparison))

    # ROC curves (binary only)
    if bundle["is_binary"]:
        st.subheader("ROC curves")
        roc = visualize.plot_roc_curves(bundle["results"], bundle["y_test"])
        if roc is not None:
            st.pyplot(roc)
        else:
            st.caption("ROC unavailable (no probability estimates).")

    st.divider()
    st.subheader("Confusion matrices")
    results = bundle["results"]
    names = list(results.keys())
    cols = st.columns(min(3, len(names)))
    for i, name in enumerate(names):
        with cols[i % len(cols)]:
            fig = visualize.plot_confusion_matrix(
                results[name]["confusion_matrix"], class_labels, name
            )
            st.pyplot(fig)

    st.divider()
    st.subheader(f"Feature importance — {best}")
    try:
        fig = visualize.plot_feature_importance(
            results[best]["pipeline"], bundle["X_test"], bundle["y_test"]
        )
        if fig is not None:
            st.pyplot(fig)
        else:
            st.caption("Feature importance is not available for this model.")
    except Exception as exc:  # noqa: BLE001
        st.caption(f"Could not compute feature importance: {exc}")

    # Per-model details (CV, best params)
    with st.expander("Per-model details (CV scores, tuned params)"):
        for name, res in results.items():
            line = f"**{name}** — fit {res['fit_time']:.3f}s"
            if res.get("cv_mean") is not None:
                line += f" · CV F1 = {res['cv_mean']:.3f} ± {res['cv_std']:.3f}"
            if res.get("best_params"):
                line += f" · best params: `{res['best_params']}`"
            st.write(line)


# --------------------------------------------------------------------------- #
# Tab D — Predict
# --------------------------------------------------------------------------- #
def _active_prediction_context():
    """Return (schema, mapping, model_names, loader) from session or disk.

    ``loader(name)`` returns a fitted pipeline. Prefers in-session results;
    falls back to models persisted on disk so prediction works after a restart.
    """
    bundle = st.session_state.bundle
    if bundle is not None:
        results = bundle["results"]
        return (
            bundle["feature_schema"],
            bundle["target_mapping"],
            list(results.keys()),
            lambda name: results[name]["pipeline"],
        )

    meta = _disk_metadata()
    if meta is not None:
        return (
            meta["feature_schema"],
            meta["target_mapping"],
            list(meta["model_files"].keys()),
            lambda name: trainer.load_saved_model(name),
        )
    return None


def render_predict_tab() -> None:
    st.header("4 · Real-time prediction")
    ctx = _active_prediction_context()
    if ctx is None:
        st.info("Train models first (or load a saved model) to make predictions.")
        return

    schema, mapping, model_names, load_pipeline = ctx
    if st.session_state.bundle is None:
        st.caption("Using models previously saved to disk.")

    model_name = st.selectbox("Model", options=model_names)

    st.subheader("Enter feature values")
    st.caption("Defaults are the dataset's typical values.")

    inputs: dict[str, object] = {}
    feature_items = list(schema.items())
    n_cols = 3
    cols = st.columns(n_cols)
    for i, (feat, spec) in enumerate(feature_items):
        with cols[i % n_cols]:
            if spec["type"] == "numeric":
                lo, hi = float(spec["min"]), float(spec["max"])
                # Pad the range a little so users aren't boxed in by observed data.
                span = (hi - lo) or 1.0
                inputs[feat] = st.number_input(
                    feat,
                    min_value=lo - span,
                    max_value=hi + span,
                    value=float(spec["median"]),
                )
            else:
                options = spec["categories"]
                default = spec.get("default")
                index = options.index(default) if default in options else 0
                choice = st.selectbox(
                    feat, options=options, index=index if options else 0,
                    key=f"pred_{feat}",
                )
                inputs[feat] = choice

    st.divider()
    if st.button("🔮 Predict", type="primary", use_container_width=True):
        try:
            pipeline = load_pipeline(model_name)
            result = trainer.predict_one(pipeline, inputs, mapping)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Prediction failed: {exc}")
            return

        st.subheader("Result")
        proba = result.get("probabilities")
        confidence = max(proba.values()) if proba else None

        c1, c2 = st.columns([1, 2])
        with c1:
            st.metric("Predicted class", str(result["label"]),
                      delta=f"{confidence:.1%} confidence" if confidence else None)
        with c2:
            if proba:
                proba_df = (
                    pd.DataFrame({"class": list(proba.keys()),
                                  "probability": list(proba.values())})
                    .set_index("class")
                    .sort_values("probability", ascending=False)
                )
                st.bar_chart(proba_df)
            else:
                st.caption("This model does not provide class probabilities.")

        if proba:
            st.caption("Per-class probabilities")
            st.dataframe(
                pd.DataFrame(
                    [{"class": k, "probability": f"{v:.4f}"}
                     for k, v in sorted(proba.items(), key=lambda x: -x[1])]
                ),
                use_container_width=True, hide_index=True,
            )


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    st.title("Interactive Machine Learning Classification System")
    st.caption(
        "Naive Bayes · Decision Tree · Random Forest · XGBoost · SVM — "
        "train, compare and predict from your browser."
    )

    tab_data, tab_train, tab_results, tab_predict = st.tabs(
        ["📁 Data", "⚙️ Train", "📊 Results", "🔮 Predict"]
    )
    with tab_data:
        render_data_tab()
    with tab_train:
        render_train_tab()
    with tab_results:
        render_results_tab()
    with tab_predict:
        render_predict_tab()

    # Rendered last so the status block reflects state changed within this run
    # (st.sidebar.* always places content in the sidebar regardless of call order).
    render_sidebar()


if __name__ == "__main__":
    main()
