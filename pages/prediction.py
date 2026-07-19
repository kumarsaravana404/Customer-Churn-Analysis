"""
pages/prediction.py — Step 4: Prediction
Predict on training data OR upload a new dataset without the target column.
"""

import pandas as pd
import streamlit as st

from utils.styles import page_header, section_header, kpi_card
from utils.charts import risk_distribution_pie, probability_histogram
from prediction.predictor import ChurnPredictor


def render() -> None:
    page_header(
        "🔮 Churn Prediction",
        "Generate churn predictions with probability scores and risk classifications.",
    )

    if not st.session_state.get("step_model_done"):
        st.warning("⚠️ Please complete the Model Studio step first.")
        if st.button("← Back to Model Studio"):
            st.session_state["current_step"] = "model_studio"
            st.rerun()
        return

    model_dir  = st.session_state.get("model_dir", "models")
    target_col = st.session_state.get("target_col", "Churn")

    # Load predictor
    if "predictor" not in st.session_state:
        with st.spinner("Loading model artifacts…"):
            pred_obj = ChurnPredictor(model_dir)
            ok = pred_obj.load()
            if not ok:
                st.error("❌ Could not load model artifacts. Please retrain or select a model.")
                return
            st.session_state["predictor"] = pred_obj
    predictor = st.session_state["predictor"]

    # ── Choose Prediction Source ───────────────────────────────────────────────
    section_header("📋 Select Prediction Dataset", "")
    pred_source = st.radio(
        "Prediction data source:",
        ["🔄 Predict on Training Dataset", "📤 Upload New Prediction Dataset"],
        horizontal=True,
        key="pred_source_radio",
    )

    pred_df = None

    if pred_source.startswith("🔄"):
        uploaded_df = st.session_state.get("uploaded_df")
        if uploaded_df is None:
            st.error("Training dataset not found in session.")
            return
        exclude_cols = st.session_state.get("excluded_cols", [])
        # Drop target if present
        pred_input = uploaded_df.drop(columns=[target_col], errors="ignore")
        pred_df    = pred_input
        st.info(f"ℹ️ Predicting on {len(pred_df):,} rows from the training dataset.")

    else:
        new_file = st.file_uploader(
            "Upload prediction dataset (CSV / XLSX, no target column required):",
            type=["csv", "xlsx", "xls"],
            key="pred_upload",
        )
        if new_file is None:
            return
        try:
            if new_file.name.lower().endswith(".csv"):
                pred_df = pd.read_csv(new_file)
            else:
                pred_df = pd.read_excel(new_file, engine="openpyxl")
            st.success(f"✅ Loaded: {len(pred_df):,} rows × {len(pred_df.columns)} columns")
        except Exception as e:
            st.error(f"❌ Read error: {e}")
            return

    if pred_df is None or pred_df.empty:
        return

    # ── Run Predictions ───────────────────────────────────────────────────────
    already_predicted = (
        "predictions_df" in st.session_state
        and len(st.session_state["predictions_df"]) == len(pred_df)
    )

    if not already_predicted:
        with st.spinner("🔮 Running predictions…"):
            try:
                exclude_cols = st.session_state.get("excluded_cols", [])
                result_df    = predictor.predict(pred_df, exclude_cols=exclude_cols)
                st.session_state["predictions_df"] = result_df
                st.session_state["step_prediction"] = True
            except Exception as e:
                st.error(f"❌ Prediction failed: {e}")
                return

    result_df = st.session_state["predictions_df"]

    # ── Summary KPI Cards ──────────────────────────────────────────────────────
    section_header("📊 Prediction Summary", "")
    summary = ChurnPredictor.summarise_predictions(result_df)

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1: _ = st.markdown(kpi_card(f"{summary.get('total_customers',0):,}",        "Total Customers",     "👥"),    unsafe_allow_html=True)
    with c2: _ = st.markdown(kpi_card(f"{summary.get('high_risk',0):,}",              "High Risk",           "🔴", "red"),   unsafe_allow_html=True)
    with c3: _ = st.markdown(kpi_card(f"{summary.get('medium_risk',0):,}",            "Medium Risk",         "🟡", "amber"), unsafe_allow_html=True)
    with c4: _ = st.markdown(kpi_card(f"{summary.get('low_risk',0):,}",               "Low Risk",            "🟢", "green"), unsafe_allow_html=True)
    with c5: _ = st.markdown(kpi_card(f"{summary.get('predicted_churn_rate',0):.1f}%","Predicted Churn Rate","📉", "red"),   unsafe_allow_html=True)

    # ── Charts ────────────────────────────────────────────────────────────────
    _ = st.markdown("<br>", unsafe_allow_html=True)
    chart1, chart2 = st.columns(2)

    with chart1:
        section_header("🥧 Risk Distribution", "")
        risk_counts = result_df["Risk_Level"].value_counts().to_dict()
        fig_pie = risk_distribution_pie(risk_counts)
        st.plotly_chart(fig_pie, use_container_width=True)

    with chart2:
        section_header("📈 Probability Distribution", "")
        probs = result_df["Churn_Probability"].tolist()
        fig_hist = probability_histogram(probs)
        st.plotly_chart(fig_hist, use_container_width=True)

    # ── Prediction Table ──────────────────────────────────────────────────────
    section_header("📋 Full Prediction Results", "")

    # Risk level filter
    risk_filter = st.multiselect(
        "Filter by Risk Level:",
        ["High", "Medium", "Low"],
        default=["High", "Medium", "Low"],
        key="risk_filter",
    )
    filtered_df = result_df[result_df["Risk_Level"].isin(risk_filter)] if risk_filter else result_df

    # Show prediction columns prominently
    display_cols = ["Churn_Prediction", "Churn_Probability", "Risk_Level"] + [
        c for c in result_df.columns
        if c not in ["Churn_Prediction", "Churn_Probability", "Risk_Level"]
    ]
    display_df = filtered_df[display_cols].copy()
    display_df["Churn_Probability"] = display_df["Churn_Probability"].map(lambda x: f"{x*100:.2f}%")

    st.dataframe(display_df, use_container_width=True, height=350)
    st.caption(f"Showing {len(filtered_df):,} of {len(result_df):,} predictions")

    # ── Proceed Button ─────────────────────────────────────────────────────────
    _ = st.markdown("<br>", unsafe_allow_html=True)
    col_btn, col_tip = st.columns([1, 3])
    with col_btn:
        if st.button("🧠 Proceed to Explainable AI →", type="primary", use_container_width=True):
            st.session_state["current_step"] = "explainability"
            st.rerun()
    with col_tip:
        _ = st.markdown("""
        <div class='insight-box' style='margin-top:8px'>
            Next: SHAP explanations will reveal which features drive each customer's churn risk.
        </div>""", unsafe_allow_html=True)
