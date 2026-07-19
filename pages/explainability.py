"""
pages/explainability.py — Step 5: Explainable AI (SHAP)
Global beeswarm + bar charts + per-customer waterfall + contribution table.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from utils.styles import page_header, section_header, kpi_card
from utils.charts import shap_importance_bar, churn_gauge
from explainability.shap_explainer import SHAPExplainer


def render() -> None:
    page_header(
        "🧠 Explainable AI (SHAP)",
        "Understand why the model makes each prediction — globally and per customer.",
    )

    if not st.session_state.get("step_prediction"):
        st.warning("⚠️ Please complete the Prediction step first.")
        if st.button("← Back to Prediction"):
            st.session_state["current_step"] = "prediction"
            st.rerun()
        return

    shap_exp: SHAPExplainer = st.session_state.get("shap_explainer")
    X_train  = st.session_state.get("X_train_scaled")
    pred_df  = st.session_state.get("predictions_df")

    if shap_exp is None or not shap_exp._fitted:
        # Attempt to build from saved artifacts
        model_dir  = st.session_state.get("model_dir")
        if model_dir and X_train is not None:
            try:
                import joblib
                from pathlib import Path
                xgb_path = Path(model_dir) / "xgb_model.pkl"
                model    = joblib.load(str(xgb_path)) if xgb_path.exists() else None
                if model is not None:
                    shap_exp = SHAPExplainer(model, X_train)
                    with st.spinner("Computing SHAP values…"):
                        shap_exp.fit()
                    st.session_state["shap_explainer"] = shap_exp
            except Exception as e:
                st.error(f"❌ Could not load SHAP explainer: {e}")
                return

    if shap_exp is None:
        st.info("ℹ️ SHAP explainability is only available after training a new model (not for legacy models in all cases).")
        _proceed_button()
        return

    feat_names, mean_shap = shap_exp.get_mean_abs_shap()

    # ═══════════════════════════════════════════════════════════════════════════
    # GLOBAL EXPLANATIONS
    # ═══════════════════════════════════════════════════════════════════════════
    tab_global, tab_per_customer = st.tabs(["🌍 Global Explanations", "👤 Per-Customer Deep Dive"])

    with tab_global:
        section_header("⭐ Top Feature Importance (SHAP)", "")
        if feat_names:
            fig_bar = shap_importance_bar(feat_names, mean_shap, top_n=15)
            st.plotly_chart(fig_bar, use_container_width=True)

        section_header("🐝 SHAP Beeswarm Plot", "")
        _ = st.markdown("""
        <div class='insight-box'>
            The beeswarm plot shows how each feature affects model output across all training samples.
            Red = high feature value, Blue = low value. Points to the right = increases churn probability.
        </div>""", unsafe_allow_html=True)

        with st.spinner("Generating beeswarm plot…"):
            beeswarm_fig = shap_exp.plot_beeswarm(max_display=15)
            if beeswarm_fig is not None:
                st.pyplot(beeswarm_fig, use_container_width=True)
            else:
                # Fallback: bar chart
                if feat_names:
                    fig2 = shap_importance_bar(feat_names, mean_shap, top_n=12,
                                               title="SHAP Feature Importance (Global)")
                    st.plotly_chart(fig2, use_container_width=True)

        # Top 5 Feature Explanations
        if feat_names:
            section_header("📝 Feature Impact Summary (Top 10)", "")
            summary_rows = []
            for fn, sv in zip(feat_names[:10], mean_shap[:10]):
                summary_rows.append({
                    "Feature":         fn,
                    "Mean |SHAP|":     round(sv, 4),
                    "Business Impact": _feature_business_insight(fn),
                })
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    # ═══════════════════════════════════════════════════════════════════════════
    # PER-CUSTOMER EXPLANATIONS
    # ═══════════════════════════════════════════════════════════════════════════
    with tab_per_customer:
        if pred_df is None or pred_df.empty:
            st.info("No predictions available.")
            return

        section_header("👤 Select a Customer", "")

        # Customer selector
        display_index = list(range(min(100, len(pred_df))))
        customer_idx  = st.selectbox(
            "Select customer row index:",
            display_index,
            format_func=lambda i: (
                f"Row {i} — Risk: {pred_df.iloc[i]['Risk_Level']} "
                f"({float(pred_df.iloc[i]['Churn_Probability'])*100:.1f}%)"
                if "Risk_Level" in pred_df.columns else f"Row {i}"
            ),
            key="customer_select_shap",
        )

        if X_train is None:
            st.info("Training data not available for per-customer SHAP.")
            return

        # Get the scaled row from training data matching this index
        try:
            X_row = X_train.iloc[[customer_idx]].reset_index(drop=True)
        except IndexError:
            st.warning("Row index out of range.")
            return

        cust_row   = pred_df.iloc[customer_idx]
        prob       = float(cust_row.get("Churn_Probability", 0))
        risk_level = str(cust_row.get("Risk_Level", "Low"))
        pred_val   = int(cust_row.get("Churn_Prediction", 0))

        alert_class  = {"High": "alert-high", "Medium": "alert-medium", "Low": "alert-low"}

        # Risk gauge + alert
        g_col, a_col = st.columns([1, 2])
        with g_col:
            fig_gauge = churn_gauge(prob, "Churn Risk Score")
            st.plotly_chart(fig_gauge, use_container_width=True)
        with a_col:
            _ = st.markdown(f"""
            <div class='{alert_class.get(risk_level,"alert-info")}'>
                <div style='font-size:1.2rem;font-weight:800'>
                    ⚠️ {risk_level.upper()} CHURN RISK
                </div>
                <div style='font-size:2rem;font-weight:800;margin:6px 0'>
                    {prob*100:.1f}% Probability
                </div>
                <div>Prediction: {"Likely to Churn" if pred_val == 1 else "Likely to Stay"}</div>
            </div>""", unsafe_allow_html=True)

        # Waterfall chart
        section_header("💧 SHAP Waterfall Chart", "")
        _ = st.markdown("""
        <div class='insight-box'>
            The waterfall chart shows how each feature pushes the prediction from the baseline
            (average) toward the final churn score. Red bars increase churn probability; blue bars decrease it.
        </div>""", unsafe_allow_html=True)

        with st.spinner("Generating waterfall chart…"):
            wf_fig = shap_exp.plot_waterfall(X_row)
            if wf_fig is not None:
                st.pyplot(wf_fig, use_container_width=True)

        # Contribution Table
        section_header("📊 Feature Contribution Table", "")
        try:
            result = shap_exp.explain_single_row(X_row)
            contrib = result.get("contributions", [])
            if contrib:
                contrib_df = pd.DataFrame(contrib).drop(columns=["abs_shap"], errors="ignore")
                contrib_df = contrib_df.rename(columns={
                    "Feature":    "Feature",
                    "Value":      "Feature Value",
                    "SHAP Value": "SHAP Contribution",
                    "Direction":  "Impact",
                })
                # Color the Direction column
                st.dataframe(
                    contrib_df.style.applymap(
                        lambda v: "color: #f87171;" if "↑" in str(v) else "color: #34d399;",
                        subset=["Impact"],
                    ).format({"SHAP Contribution": "{:.4f}", "Feature Value": "{:.4f}"}),
                    use_container_width=True,
                    height=350,
                )
        except Exception as e:
            st.warning(f"Could not compute contribution table: {e}")

    st.session_state["step_explainability"] = True
    _proceed_button()


def _feature_business_insight(feature: str) -> str:
    """Map feature name to a business insight string."""
    feature_lower = feature.lower()
    mapping = {
        "contract":           "Month-to-month contracts = highest churn risk",
        "tenure":             "Short tenure customers are at highest risk",
        "monthlycharges":     "High monthly charges increase churn probability",
        "totalcharges":       "Low total charges = short-term customer",
        "internetservice":    "Fiber optic users churn more than DSL",
        "onlinesecurity":     "Lack of security add-on increases risk",
        "techsupport":        "No tech support increases churn likelihood",
        "paymentmethod":      "Electronic check correlated with higher churn",
        "paperlessbilling":   "Paperless billing users churn slightly more",
        "numofproducts":      "Customers with 1 product churn most",
        "isactivemember":     "Inactive members are very high risk",
        "balance":            "High balance customers at risk if inactive",
        "creditscore":        "Credit score impacts financial stability",
        "age":                "Older customers tend to be more loyal",
        "estimatedsalary":    "Salary weakly correlated with retention",
    }
    for key, insight in mapping.items():
        if key in feature_lower:
            return insight
    return "Significant predictor in the trained model"


def _proceed_button() -> None:
    _ = st.markdown("<br>", unsafe_allow_html=True)
    col_btn, col_tip = st.columns([1, 3])
    with col_btn:
        if st.button("💡 Proceed to Business Insights →", type="primary", use_container_width=True):
            st.session_state["current_step"] = "insights"
            st.rerun()
    with col_tip:
        _ = st.markdown("""
        <div class='insight-box' style='margin-top:8px'>
            Next: AI-generated business insights, retention recommendations, and customer segmentation.
        </div>""", unsafe_allow_html=True)
