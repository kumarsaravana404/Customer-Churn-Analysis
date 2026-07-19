"""
pages/train.py — Step 3A: AutoML Training
Validates dataset → trains 5 models with live progress → shows champion + metrics.
"""

import time
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st

from utils.styles import page_header, section_header, kpi_card, alert_box
from utils.charts import (
    model_comparison_chart, roc_curve_chart,
    confusion_matrix_chart, feature_importance_chart,
)
from preprocessing.preprocessor import UniversalPreprocessor
from training.auto_trainer import AutoMLTrainer
from explainability.shap_explainer import SHAPExplainer


def render() -> None:
    page_header(
        "🏋️ AutoML Model Training",
        "Train, evaluate, and compare multiple ML algorithms automatically. The champion model is saved.",
    )

    df           = st.session_state.get("uploaded_df")
    target_col   = st.session_state.get("target_col")
    exclude_cols = st.session_state.get("excluded_cols", [])
    features     = st.session_state.get("features_to_use", [])

    if df is None or not target_col:
        st.warning("⚠️ Please complete upload and analysis steps first.")
        if st.button("← Back to Analysis"):
            st.session_state["current_step"] = "analysis"
            st.rerun()
        return

    # ── Dataset Validation ────────────────────────────────────────────────────
    section_header("✅ Dataset Validation", "")
    preprocessor_check = UniversalPreprocessor()
    is_ready, issues   = preprocessor_check.validate_for_training(df, target_col, exclude_cols)

    n_rows    = len(df)
    n_miss    = int(df.isnull().sum().sum())
    n_dup     = int(df.duplicated().sum())
    miss_pct  = round(n_miss / max(n_rows * len(df.columns), 1) * 100, 1)
    n_feat    = len(features)

    # Class balance check
    try:
        vc     = df[target_col].value_counts(normalize=True)
        min_cl = f"{vc.min()*100:.1f}%"
    except Exception:
        min_cl = "N/A"

    checks = [
        ("Rows",               f"{n_rows:,}", n_rows >= 100),
        ("Feature Columns",    str(n_feat),   n_feat >= 2),
        ("Missing % Overall",  f"{miss_pct}%",miss_pct < 50),
        ("Duplicate Rows",     str(n_dup),    True),
        ("Target Column",      target_col,    target_col in df.columns),
        ("Minority Class",     min_cl,        True),
    ]

    cols_v = st.columns(3)
    for i, (label, val, ok) in enumerate(checks):
        with cols_v[i % 3]:
            icon = "✅" if ok else "❌"
            color = "green" if ok else "red"
            _ = st.markdown(kpi_card(f"{icon} {val}", label, color=color), unsafe_allow_html=True)

    if not is_ready:
        _ = st.markdown(f"""
        <div class='validation-error'>
            <div style='font-size:1.1rem;font-weight:700;color:#f87171'>
                ❌ Cannot Train — Issues Found
            </div>
            <ul style='margin:10px 0 0 0;color:#fca5a5;font-size:0.9rem'>
                {''.join(f"<li>{i}</li>" for i in issues)}
            </ul>
        </div>""", unsafe_allow_html=True)
        return
    else:
        _ = st.markdown("""
        <div class='validation-ready'>
            <div style='font-size:1.2rem;font-weight:700;color:#34d399'>
                ✅ Dataset is Ready for Training
            </div>
        </div>""", unsafe_allow_html=True)

    # ── Training Config Summary ───────────────────────────────────────────────
    _ = st.markdown("<br>", unsafe_allow_html=True)
    section_header("⚙️ Training Configuration", "")
    _ = st.markdown(f"""
    <div class='glass-sm'>
        <div style='display:grid;grid-template-columns:repeat(3,1fr);gap:12px'>
            <div><div style='color:#6b7280;font-size:0.75rem;text-transform:uppercase'>Target Column</div>
                 <div style='color:#c7d2fe;font-weight:600'>{target_col}</div></div>
            <div><div style='color:#6b7280;font-size:0.75rem;text-transform:uppercase'>Training Rows</div>
                 <div style='color:#c7d2fe;font-weight:600'>{n_rows:,}</div></div>
            <div><div style='color:#6b7280;font-size:0.75rem;text-transform:uppercase'>Feature Count</div>
                 <div style='color:#c7d2fe;font-weight:600'>{n_feat}</div></div>
            <div><div style='color:#6b7280;font-size:0.75rem;text-transform:uppercase'>Test Split</div>
                 <div style='color:#c7d2fe;font-weight:600'>80/20 Stratified</div></div>
            <div><div style='color:#6b7280;font-size:0.75rem;text-transform:uppercase'>Algorithms</div>
                 <div style='color:#c7d2fe;font-weight:600'>5 Models</div></div>
            <div><div style='color:#6b7280;font-size:0.75rem;text-transform:uppercase'>Selection</div>
                 <div style='color:#c7d2fe;font-weight:600'>Best ROC-AUC</div></div>
        </div>
    </div>""", unsafe_allow_html=True)

    # ── Train Button ──────────────────────────────────────────────────────────
    already_trained = st.session_state.get("step_model_done") and \
                      st.session_state.get("model_source") == "new"

    if already_trained:
        st.success("✅ Model already trained this session. Scroll down to see results.")
        _show_results()
        _proceed_button()
        return

    _ = st.markdown("<br>", unsafe_allow_html=True)
    if not st.button("🚀 Start AutoML Training", type="primary", use_container_width=False):
        return

    # ── Training Progress ─────────────────────────────────────────────────────
    progress_placeholder = st.empty()
    status_placeholder   = st.empty()
    progress_bar         = progress_placeholder.progress(0)

    status_log: list = []

    def update_progress(msg: str, fraction: float) -> None:
        progress_bar.progress(min(fraction, 1.0))
        status_log.append(msg)
        status_placeholder.markdown(
            f"<div class='insight-box'>⚙️ {msg}</div>",
            unsafe_allow_html=True,
        )

    # Create session folder
    session_id  = str(uuid.uuid4())[:8]
    session_dir = Path("uploads") / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    st.session_state["session_id"]  = session_id
    st.session_state["session_dir"] = str(session_dir)

    update_progress("Preprocessing data…", 0.05)

    # Preprocessing
    try:
        prep = UniversalPreprocessor()
        X_train, X_test, y_train, y_test, prep_stats = prep.preprocess(
            df, target_col, exclude_cols
        )
        update_progress(
            f"Preprocessing done — {prep_stats['train_rows']:,} train rows, "
            f"{prep_stats['test_rows']:,} test rows, {prep_stats['n_features']} features",
            0.15,
        )
    except Exception as e:
        st.error(f"❌ Preprocessing failed: {e}")
        return

    # AutoML Training
    trainer = AutoMLTrainer(session_dir=str(session_dir))

    def prog_cb(msg: str, frac: float) -> None:
        update_progress(msg, 0.15 + frac * 0.70)

    try:
        results, champion_name = trainer.train(X_train, X_test, y_train, y_test, prog_cb)
    except Exception as e:
        st.error(f"❌ Training failed: {e}")
        return

    update_progress(f"Saving model artifacts…", 0.87)

    # Save artifacts
    artifact_paths = trainer.save_artifacts(
        preprocessor   = prep,
        dataset_name   = st.session_state.get("dataset_name", "custom"),
        training_rows  = prep_stats["n_rows_used"],
        n_features     = prep_stats["n_features"],
    )

    # Fit SHAP
    update_progress("Computing SHAP explanations…", 0.92)
    try:
        xgb_or_best = trainer.xgb_model or trainer.champion_model
        shap_exp    = SHAPExplainer(xgb_or_best, X_train)
        shap_fitted = shap_exp.fit()
        if shap_fitted:
            shap_path = str(Path(session_dir) / "models" / "shap_explainer.pkl")
            shap_exp.save(shap_path)
            st.session_state["shap_explainer"]   = shap_exp
            st.session_state["X_train_scaled"]   = X_train
            artifact_paths["shap_explainer"]     = shap_path
    except Exception as e:
        print(f"SHAP fitting failed (non-fatal): {e}")

    progress_bar.progress(1.0)
    status_placeholder.markdown(
        f"<div class='rec-box'>🎉 Training complete! Champion: <b>{champion_name}</b></div>",
        unsafe_allow_html=True,
    )

    # Store in session
    st.session_state["trainer"]          = trainer
    st.session_state["preprocessor"]     = prep
    st.session_state["champion_name"]    = champion_name
    st.session_state["model_results"]    = results
    st.session_state["model_dir"]        = str(Path(session_dir) / "models")
    st.session_state["model_source"]     = "new"
    st.session_state["step_model_done"]  = True
    st.session_state["X_test_scaled"]    = X_test
    st.session_state["y_test"]           = y_test
    st.session_state["prep_stats"]       = prep_stats
    st.session_state["artifact_paths"]   = artifact_paths

    st.rerun()


def _show_results() -> None:
    """Display training results — champion banner, metrics table, charts."""
    results       = st.session_state.get("model_results", {})
    champion_name = st.session_state.get("champion_name", "")
    trainer       = st.session_state.get("trainer")
    prep_stats    = st.session_state.get("prep_stats", {})

    if not results or not champion_name:
        return

    champion_metrics = results.get(champion_name, {})

    # ── Champion Banner ────────────────────────────────────────────────────────
    section_header("🏆 Champion Model", "")
    _ = st.markdown(f"""
    <div class='champion-banner'>
        <div class='champion-trophy'>🏆</div>
        <div>
            <div class='champion-name'>{champion_name}</div>
            <div class='champion-sub'>
                Accuracy: {champion_metrics.get('Accuracy', 0)*100:.2f}% &nbsp;|&nbsp;
                ROC-AUC: {champion_metrics.get('ROC-AUC', 0)*100:.2f}% &nbsp;|&nbsp;
                F1: {champion_metrics.get('F1 Score', 0)*100:.2f}% &nbsp;|&nbsp;
                Training Time: {champion_metrics.get('training_time_sec', 0):.2f}s &nbsp;|&nbsp;
                Rows Used: {prep_stats.get('n_rows_used', 0):,} &nbsp;|&nbsp;
                Features: {prep_stats.get('n_features', 0)}
            </div>
        </div>
    </div>""", unsafe_allow_html=True)

    # ── Metrics Comparison Table ────────────────────────────────────────────────
    section_header("📊 All Models Comparison", "")
    if trainer is not None:
        results_df = trainer.get_results_dataframe()
        # Color the champion row
        st.dataframe(
            results_df.style.format({
                "Accuracy": "{:.2%}", "Precision": "{:.2%}",
                "Recall": "{:.2%}", "F1 Score": "{:.2%}", "ROC-AUC": "{:.2%}",
                "Train Time (s)": "{:.2f}",
            }),
            use_container_width=True,
        )

    # ── Charts Row ──────────────────────────────────────────────────────────────
    if results:
        ch1, ch2 = st.columns(2)

        with ch1:
            section_header("📈 ROC Curve Comparison", "")
            roc_data = {
                name: {
                    "fpr":     m.get("ROC Curve", {}).get("fpr", []),
                    "tpr":     m.get("ROC Curve", {}).get("tpr", []),
                    "roc_auc": m.get("ROC-AUC", 0),
                }
                for name, m in results.items() if "error" not in m
            }
            fig_roc = roc_curve_chart(roc_data)
            st.plotly_chart(fig_roc, use_container_width=True)

        with ch2:
            section_header("🔲 Champion Confusion Matrix", "")
            cm = champion_metrics.get("Confusion Matrix", [[0, 0], [0, 0]])
            fig_cm = confusion_matrix_chart(cm)
            st.plotly_chart(fig_cm, use_container_width=True)

    # Feature Importance (if XGBoost / tree model available)
    shap_exp = st.session_state.get("shap_explainer")
    if shap_exp is not None:
        section_header("⭐ Feature Importance (SHAP)", "")
        feat_names, shap_vals = shap_exp.get_mean_abs_shap()
        if feat_names:
            fig_fi = feature_importance_chart(feat_names, shap_vals, top_n=15)
            st.plotly_chart(fig_fi, use_container_width=True)


def _proceed_button() -> None:
    _ = st.markdown("<br>", unsafe_allow_html=True)
    col_btn, col_tip = st.columns([1, 3])
    with col_btn:
        if st.button("🔮 Proceed to Prediction →", type="primary", use_container_width=True):
            st.session_state["current_step"] = "prediction"
            st.rerun()
    with col_tip:
        _ = st.markdown("""
        <div class='insight-box' style='margin-top:8px'>
            Next: Upload a new prediction dataset or generate predictions on your training data.
        </div>""", unsafe_allow_html=True)
