"""
pages/reports.py — Step 8: Reports & Downloads
Download prediction CSV, Excel workbook, and corporate-branded PDF report.
"""

from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from utils.styles import page_header, section_header
from utils.export import df_to_csv_bytes, df_to_excel_bytes, generate_platform_pdf


def render() -> None:
    page_header(
        "📄 Reports & Downloads",
        "Export your complete churn analysis as CSV, Excel, or a corporate-branded PDF report.",
    )

    pred_df   = st.session_state.get("predictions_df")
    dataset_n = st.session_state.get("dataset_name", "customer_dataset")
    target_c  = st.session_state.get("target_col", "Churn")

    if pred_df is None or pred_df.empty:
        st.warning("⚠️ No predictions available. Please complete the Prediction step first.")
        if st.button("← Back to Prediction"):
            st.session_state["current_step"] = "prediction"
            st.rerun()
        return

    uploaded_df      = st.session_state.get("uploaded_df")
    analysis_report  = st.session_state.get("analysis_report", {})
    dq_score         = analysis_report.get("dq_score", 0.0)
    champion_name    = st.session_state.get("champion_name", "Unknown")
    model_results    = st.session_state.get("model_results", {})
    recommendations  = st.session_state.get("recommendations", [])
    high_risk_df     = st.session_state.get("high_risk_df", pd.DataFrame())
    session_id       = st.session_state.get("session_id", "")
    shap_exp         = st.session_state.get("shap_explainer")

    champion_metrics = model_results.get(champion_name, {})
    metrics_clean    = {
        k: v for k, v in champion_metrics.items()
        if isinstance(v, (int, float)) and k not in ["Confusion Matrix"]
    }

    feature_importance = []
    if shap_exp and shap_exp._fitted:
        fn, sv = shap_exp.get_mean_abs_shap()
        feature_importance = list(zip(fn, sv))[:20]

    n_rows = len(uploaded_df) if uploaded_df is not None else len(pred_df)
    n_cols = len(uploaded_df.columns) if uploaded_df is not None else len(pred_df.columns)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = dataset_n.replace(".csv", "").replace(".xlsx", "").replace(" ", "_")

    # ── Report Format Cards ───────────────────────────────────────────────────
    _ = st.markdown("<br>", unsafe_allow_html=True)
    r1, r2, r3 = st.columns(3)

    # ── CSV ───────────────────────────────────────────────────────────────────
    with r1:
        _ = st.markdown("""
        <div class='choice-card' style='text-align:center;padding:30px 20px'>
            <div style='font-size:3rem'>📊</div>
            <div class='choice-card-title' style='font-size:1.2rem'>Prediction CSV</div>
            <div class='choice-card-desc'>
                Complete predictions table with Probability and Risk Level columns.
                Ready for import into Excel, BI tools, or CRM systems.
            </div>
        </div>""", unsafe_allow_html=True)
        _ = st.markdown("<br>", unsafe_allow_html=True)
        csv_bytes = df_to_csv_bytes(pred_df)
        _ = st.download_button(
            label="⬇️ Download CSV",
            data=csv_bytes,
            file_name=f"{base_name}_predictions_{ts}.csv",
            mime="text/csv",
            use_container_width=True,
        )

    # ── Excel ─────────────────────────────────────────────────────────────────
    with r2:
        _ = st.markdown("""
        <div class='choice-card' style='text-align:center;padding:30px 20px'>
            <div style='font-size:3rem'>📋</div>
            <div class='choice-card-title' style='font-size:1.2rem'>Excel Workbook</div>
            <div class='choice-card-desc'>
                Multi-sheet workbook: Predictions + Summary Statistics + Business Recommendations.
                Perfect for stakeholder presentations.
            </div>
        </div>""", unsafe_allow_html=True)
        _ = st.markdown("<br>", unsafe_allow_html=True)
        with st.spinner("Building Excel…"):
            summary_dict = {
                "Total Customers":        len(pred_df),
                "High Risk":              (pred_df["Risk_Level"] == "High").sum(),
                "Medium Risk":            (pred_df["Risk_Level"] == "Medium").sum(),
                "Low Risk":               (pred_df["Risk_Level"] == "Low").sum(),
                "Predicted Churn Rate":   f"{(pred_df['Churn_Prediction']==1).mean()*100:.2f}%",
                "Champion Model":         champion_name,
                "Accuracy":               f"{metrics_clean.get('Accuracy', 0)*100:.2f}%",
                "ROC-AUC":                f"{metrics_clean.get('ROC-AUC', 0)*100:.2f}%",
                "Data Quality Score":     f"{dq_score:.1f}/100",
                "Dataset":                dataset_n,
                "Training Rows":          n_rows,
                "Feature Columns":        n_cols,
            }
            xl_bytes = df_to_excel_bytes(pred_df, summary_dict, recommendations)
        _ = st.download_button(
            label="⬇️ Download Excel",
            data=xl_bytes,
            file_name=f"{base_name}_report_{ts}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )

    # ── PDF ───────────────────────────────────────────────────────────────────
    with r3:
        _ = st.markdown("""
        <div class='choice-card' style='text-align:center;padding:30px 20px'>
            <div style='font-size:3rem'>📑</div>
            <div class='choice-card-title' style='font-size:1.2rem'>Corporate PDF Report</div>
            <div class='choice-card-desc'>
                Professionally branded PDF with executive summary, model metrics,
                feature importance, high-risk customers, and recommendations.
            </div>
        </div>""", unsafe_allow_html=True)
        _ = st.markdown("<br>", unsafe_allow_html=True)
        with st.spinner("Generating PDF…"):
            pdf_bytes = generate_platform_pdf(
                dataset_name       = base_name,
                total_rows         = n_rows,
                total_cols         = n_cols,
                dq_score           = dq_score,
                target_col         = target_c,
                model_name         = champion_name,
                metrics            = metrics_clean,
                feature_importance = feature_importance,
                high_risk_df       = high_risk_df,
                predictions_df     = pred_df,
                recommendations    = recommendations,
                session_id         = session_id,
            )
        if pdf_bytes:
            _ = st.download_button(
                label="⬇️ Download PDF Report",
                data=pdf_bytes,
                file_name=f"{base_name}_report_{ts}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        else:
            st.warning("PDF generation failed. Please ensure `fpdf2` is installed.")

    _ = st.markdown("<hr>", unsafe_allow_html=True)

    # ── Report Preview ─────────────────────────────────────────────────────────
    section_header("👁️ Report Preview", "")
    tab_pred, tab_summary = st.tabs(["📊 Predictions", "📋 Summary"])

    with tab_pred:
        display_df = pred_df.copy()
        if "Churn_Probability" in display_df.columns:
            display_df["Churn_Probability"] = display_df["Churn_Probability"].map(
                lambda x: f"{float(x)*100:.2f}%"
            )
        st.dataframe(display_df.head(100), use_container_width=True, height=350)
        st.caption(f"Showing first 100 of {len(pred_df):,} rows")

    with tab_summary:
        if metrics_clean:
            metrics_df = pd.DataFrame(
                [(k, f"{v*100:.2f}%" if v <= 1 else str(v)) for k, v in metrics_clean.items()],
                columns=["Metric", "Value"],
            )
            st.dataframe(metrics_df, use_container_width=True, hide_index=True)

        if recommendations:
            _ = st.markdown("<br>", unsafe_allow_html=True)
            section_header("🎯 Business Recommendations", "")
            for rec in recommendations:
                _ = st.markdown(f"<div class='rec-box'>• {rec}</div>", unsafe_allow_html=True)

    # ── Start Over ─────────────────────────────────────────────────────────────
    _ = st.markdown("<br><hr>", unsafe_allow_html=True)
    section_header("🔄 Start a New Analysis", "")
    _ = st.markdown("""
    <div class='insight-box'>
        Click "Start Over" to clear the session and upload a new dataset. Your trained models
        will remain saved in the Model Library.
    </div>""", unsafe_allow_html=True)
    _ = st.markdown("<br>", unsafe_allow_html=True)

    if st.button("🔄 Start New Analysis", use_container_width=False):
        _clear_session()
        st.session_state["current_step"] = "upload"
        st.rerun()


def _clear_session() -> None:
    """Clear wizard session state (preserve model artifacts)."""
    keys_to_clear = [
        "uploaded_df", "dataset_name", "analysis_report", "target_col",
        "features_to_use", "excluded_cols", "step_upload", "step_analysis",
        "step_model_done", "step_prediction", "step_explainability", "step_insights",
        "predictions_df", "high_risk_df", "recommendations", "model_results",
        "champion_name", "predictor", "trainer", "preprocessor", "shap_explainer",
        "X_train_scaled", "X_test_scaled", "y_test", "prep_stats",
        "model_source", "selected_model", "session_id", "session_dir",
        "business_problem", "model_dir",
    ]
    for k in keys_to_clear:
        st.session_state.pop(k, None)
    # Clear analysis cache keys
    for k in list(st.session_state.keys()):
        if k.startswith("analysis_"):
            st.session_state.pop(k, None)
