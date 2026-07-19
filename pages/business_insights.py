"""
pages/business_insights.py — Step 6: AI Business Insights
Executive summary, segmentation, retention recommendations, estimated business impact.
"""

from typing import cast, Any
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from utils.styles import section_header, kpi_card, tag_chip
from utils.charts import churn_by_category, scatter_2d
from explainability.shap_explainer import SHAPExplainer


def render() -> None:
    pred_df    = st.session_state.get("predictions_df")
    uploaded   = st.session_state.get("uploaded_df")
    target_col = st.session_state.get("target_col", "Churn")
    shap_exp: SHAPExplainer = st.session_state.get("shap_explainer")

    if pred_df is None or pred_df.empty:
        st.warning("⚠️ No predictions available. Please complete the Prediction step first.")
        if st.button("← Back to Prediction"):
            st.session_state["current_step"] = "prediction"
            st.rerun()
        return

    total      = len(pred_df)
    high_risk  = (pred_df["Risk_Level"] == "High").sum()
    med_risk   = (pred_df["Risk_Level"] == "Medium").sum()
    churn_rate = float((pred_df["Churn_Prediction"] == 1).mean()) * 100
    avg_prob   = float(pred_df["Churn_Probability"].mean())

    # ── Executive Summary ─────────────────────────────────────────────────────
    section_header("📋 Executive Summary", "")
    _ = st.markdown(f"""
    <div class='glass'>
        <div style='font-size:1.1rem;font-weight:700;color:#c7d2fe;margin-bottom:12px'>
            📊 AI-Generated Churn Analysis Report
        </div>
        <p style='color:#9ca3af;line-height:1.7'>
            The AI model analyzed <b style='color:#c7d2fe'>{total:,} customers</b> and identified
            <b style='color:#f87171'>{high_risk:,} high-risk accounts</b> ({(high_risk/max(total,1)*100):.1f}%)
            that are likely to churn. The overall predicted churn rate is
            <b style='color:#fbbf24'>{churn_rate:.1f}%</b>, with an average churn probability of
            <b style='color:#818cf8'>{avg_prob*100:.1f}%</b> across the portfolio.
            Immediate retention actions on high-risk accounts can significantly reduce revenue attrition.
        </p>
    </div>""", unsafe_allow_html=True)

    # ── KPI Summary Cards ──────────────────────────────────────────────────────
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1: _ = st.markdown(kpi_card(f"{total:,}", "Total Customers", "👥"), unsafe_allow_html=True)
    with c2: _ = st.markdown(kpi_card(f"{high_risk:,}", "High Risk", "🔴", "red"), unsafe_allow_html=True)
    with c3: _ = st.markdown(kpi_card(f"{med_risk:,}", "Medium Risk", "🟡", "amber"), unsafe_allow_html=True)
    with c4: _ = st.markdown(kpi_card(f"{churn_rate:.1f}%", "Predicted Churn Rate", "📉", "red"), unsafe_allow_html=True)
    with c5: _ = st.markdown(kpi_card(f"{avg_prob*100:.1f}%", "Avg Churn Probability", "🎯"), unsafe_allow_html=True)

    _ = st.markdown("<hr>", unsafe_allow_html=True)

    # ── Top Churn Drivers (SHAP) ──────────────────────────────────────────────
    section_header("⭐ Top Churn Drivers", "")
    drivers_displayed = False
    if shap_exp is not None and shap_exp._fitted:
        feat_names, shap_vals = shap_exp.get_mean_abs_shap()
        if feat_names:
            top_n     = min(8, len(feat_names))
            top_feats = feat_names[:top_n]
            top_vals  = shap_vals[:top_n]

            driver_cols = st.columns(4)
            for i, (fn, sv) in enumerate(zip(top_feats, top_vals)):
                with driver_cols[i % 4]:
                    _ = st.markdown(f"""
                    <div class='glass-sm' style='text-align:center'>
                        <div style='font-size:1.6rem'>{'🔴' if i<2 else ('🟡' if i<5 else '🟢')}</div>
                        <div style='font-weight:700;color:#c7d2fe;font-size:0.88rem;margin:4px 0'>
                            {fn}
                        </div>
                        <div style='font-size:0.75rem;color:#6b7280'>
                            Impact Score: {sv:.4f}
                        </div>
                    </div>""", unsafe_allow_html=True)
            drivers_displayed = True

    if not drivers_displayed:
        # Fallback: correlation-based drivers
        if uploaded is not None:
            num_cols = uploaded.select_dtypes(include=[np.number]).columns.tolist()
            if num_cols and "Churn_Probability" in pred_df.columns:
                try:
                    temp = pred_df[["Churn_Probability"]].copy()
                    for c in num_cols[:5]:
                        if c in pred_df.columns:
                            temp[c] = pred_df[c]
                    corrs = temp.drop(columns=["Churn_Probability"]).corrwith(temp["Churn_Probability"]).abs().sort_values(ascending=False)
                    st.bar_chart(corrs.head(8))
                except Exception:
                    pass

    _ = st.markdown("<hr>", unsafe_allow_html=True)

    # ── High-Risk Customer List ───────────────────────────────────────────────
    section_header("🔴 High-Risk Customer Accounts", "")
    high_risk_df = pred_df[pred_df["Risk_Level"] == "High"].copy()
    high_risk_df = high_risk_df.sort_values("Churn_Probability", ascending=False)

    if not high_risk_df.empty:
        _ = st.markdown(f"""
        <div class='alert-high'>
            ⚠️ <b>{len(high_risk_df):,} customers</b> have a ≥ 70% predicted churn probability.
            Immediate retention actions are recommended for these accounts.
        </div>""", unsafe_allow_html=True)

        display_cols = ["Churn_Probability", "Risk_Level"] + [
            c for c in high_risk_df.columns
            if c not in ["Churn_Probability", "Risk_Level", "Churn_Prediction"]
        ]
        display_df = high_risk_df[display_cols].head(50).copy()
        display_df["Churn_Probability"] = display_df["Churn_Probability"].map(lambda x: f"{float(x)*100:.1f}%")
        st.dataframe(display_df, use_container_width=True, height=280)
        st.session_state["high_risk_df"] = high_risk_df
    else:
        st.success("✅ No high-risk customers found!")

    _ = st.markdown("<hr>", unsafe_allow_html=True)

    # ── Customer Segmentation ──────────────────────────────────────────────────
    section_header("🗺️ Customer Segmentation", "")

    # Try to find numeric columns for segmentation
    num_cols = [c for c in pred_df.columns
                if pd.api.types.is_numeric_dtype(pred_df[c])
                and c not in ["Churn_Prediction", "Churn_Probability"]]

    if len(num_cols) >= 2:
        seg_x = st.selectbox("X-Axis feature:", num_cols, index=0, key="seg_x")
        seg_y = st.selectbox("Y-Axis feature:", num_cols, index=min(1, len(num_cols)-1), key="seg_y")

        if seg_x is not None and seg_y is not None:
            seg_df = pred_df.copy()
            fig_seg = scatter_2d(seg_df, str(seg_x), str(seg_y), color_col="Risk_Level",
                                  title=f"Customer Segmentation: {str(seg_x)} vs {str(seg_y)}")
            st.plotly_chart(fig_seg, use_container_width=True)
    else:
        st.info("Not enough numeric columns for 2D segmentation.")

    # Risk distribution by categorical columns
    if uploaded is not None:
        cat_cols = uploaded.select_dtypes(include=["object"]).columns.tolist()
        cat_cols = [c for c in cat_cols if c != target_col and uploaded[c].nunique() <= 20]

        if cat_cols:
            section_header("📊 Churn Rate by Segment", "")
            selected_cat = st.selectbox("Select categorical column:", cat_cols, key="cat_col_seg")

            # Merge predictions with original for plotting
            if selected_cat is not None and selected_cat in uploaded.columns and len(uploaded) == len(pred_df):
                merged = pred_df.copy()
                merged[selected_cat] = uploaded[selected_cat].values
                fig_cat = churn_by_category(merged, str(selected_cat), "Churn_Prediction",
                                             title=f"Predicted Churn Rate by {str(selected_cat)}")
                st.plotly_chart(fig_cat, use_container_width=True)

    _ = st.markdown("<hr>", unsafe_allow_html=True)

    # ── AI Business Recommendations ────────────────────────────────────────────
    section_header("🎯 Retention Recommendations", "")
    recommendations = _generate_recommendations(pred_df, shap_exp, uploaded, target_col)
    st.session_state["recommendations"] = recommendations

    for i, rec in enumerate(recommendations):
        icon = ["🎯", "💰", "📞", "🔒", "📧", "🎁", "📊", "🔄"][i % 8]
        _ = st.markdown(f"""
        <div class='rec-box'>
            <b>{icon} Recommendation {i+1}:</b> {rec}
        </div>""", unsafe_allow_html=True)

    _ = st.markdown("<hr>", unsafe_allow_html=True)

    # ── Estimated Business Impact ─────────────────────────────────────────────
    section_header("💰 Estimated Business Impact", "")
    _render_business_impact(pred_df)

    st.session_state["step_insights"] = True

    # ── Proceed Button ─────────────────────────────────────────────────────────
    _ = st.markdown("<br>", unsafe_allow_html=True)
    col_btn, col_tip = st.columns([1, 3])
    with col_btn:
        if st.button("📊 View Training History →", type="primary", use_container_width=True):
            st.session_state["current_step"] = "history"
            st.rerun()
    with col_tip:
        _ = st.markdown("""
        <div class='insight-box' style='margin-top:8px'>
            Next: Review your training history and manage model versions.
        </div>""", unsafe_allow_html=True)


def _generate_recommendations(pred_df, shap_exp, uploaded_df, target_col) -> list:
    """Generate actionable retention recommendations based on prediction data + SHAP."""
    recs = []
    total     = len(pred_df)
    high_risk = (pred_df["Risk_Level"] == "High").sum()
    med_risk  = (pred_df["Risk_Level"] == "Medium").sum()

    recs.append(
        f"Launch an immediate outreach campaign targeting the {high_risk:,} high-risk customers "
        f"({(high_risk/max(total,1)*100):.1f}% of portfolio). Proactive engagement can reduce churn by 20–40%."
    )

    if shap_exp is not None and shap_exp._fitted:
        feat_names, _ = shap_exp.get_mean_abs_shap()
        top3 = feat_names[:3]
        for fn in top3:
            fl = fn.lower()
            if "contract" in fl:
                recs.append("Convert month-to-month customers to annual contracts with targeted discount offers (up to 15% discount).")
            elif "tenure" in fl:
                recs.append("Implement a '90-Day Early-Lifecycle Program' for new customers: onboarding calls, feature tours, and check-in emails.")
            elif "charge" in fl or "price" in fl or "bill" in fl:
                recs.append("Offer billing credits or plan downgrades to customers with high charges and elevated churn risk.")
            elif "security" in fl or "support" in fl:
                recs.append("Bundle complementary security/support add-ons for high-risk accounts to increase stickiness.")
            elif "payment" in fl:
                recs.append("Incentivize migration from manual payment methods to automatic billing (reduces churn by ~10%).")
            elif "product" in fl or "account" in fl:
                recs.append("Cross-sell additional products to single-product customers — customers with 2+ products churn 50% less.")

    recs.append(
        f"Create a 'Loyalty Rewards' program for {med_risk:,} medium-risk customers to prevent migration to high-risk."
    )
    recs.append(
        "Set up automated risk-scoring alerts: trigger an account manager call whenever a customer's "
        "predicted churn probability exceeds 60%."
    )
    recs.append(
        "Use the SHAP per-customer explanations to personalize retention messages — "
        "customers respond 3x better to personalized vs generic outreach."
    )

    return recs[:8]


def _render_business_impact(pred_df: pd.DataFrame) -> None:
    """Compute and display estimated business impact metrics."""
    total         = len(pred_df)
    churners      = int((pred_df["Churn_Prediction"] == 1).sum())
    churn_pct     = churners / max(total, 1) * 100

    # Try to find a monthly charges column for MRR estimation
    mrr_col = None
    for cname in ["MonthlyCharges", "monthly_charges", "mrr", "monthly_fee", "amount"]:
        for actual_col in pred_df.columns:
            if actual_col.lower().replace(" ", "").replace("_","") == cname.lower().replace("_",""):
                mrr_col = actual_col
                break
        if mrr_col:
            break

    if mrr_col:
        high_risk_df = pred_df[pred_df["Risk_Level"] == "High"]
        mrr_at_risk  = float(cast(Any, high_risk_df[mrr_col].sum()))
        arr_at_risk  = mrr_at_risk * 12

        im1, im2, im3, im4 = st.columns(4)
        with im1: _ = st.markdown(kpi_card(f"{churners:,}", "Predicted Churners", "⚠️", "red"), unsafe_allow_html=True)
        with im2: _ = st.markdown(kpi_card(f"${mrr_at_risk:,.0f}", "MRR at Risk", "💸", "red"), unsafe_allow_html=True)
        with im3: _ = st.markdown(kpi_card(f"${arr_at_risk:,.0f}", "ARR at Risk", "📅", "red"), unsafe_allow_html=True)
        with im4:
            saved = mrr_at_risk * 0.30   # Assume 30% retention rate from campaign
            _ = st.markdown(kpi_card(f"${saved:,.0f}", "Potential MRR Saved", "💰", "green"), unsafe_allow_html=True)

        _ = st.markdown(f"""
        <div class='rec-box'>
            💡 <b>Business Impact Estimate:</b> A targeted retention campaign achieving 30% save rate on
            high-risk accounts would protect approximately <b>${mrr_at_risk * 0.3:,.0f}/month</b>
            and <b>${arr_at_risk * 0.3:,.0f}/year</b> in recurring revenue.
        </div>""", unsafe_allow_html=True)
    else:
        im1, im2 = st.columns(2)
        with im1: _ = st.markdown(kpi_card(f"{churners:,}", "Predicted Churners", "⚠️", "red"), unsafe_allow_html=True)
        with im2: _ = st.markdown(kpi_card(f"{churn_pct:.1f}%", "Predicted Churn Rate", "📉", "red"), unsafe_allow_html=True)

        _ = st.markdown("""
        <div class='insight-box'>
            💡 To see revenue impact estimates, ensure your dataset includes a monthly revenue / charges column.
        </div>""", unsafe_allow_html=True)
