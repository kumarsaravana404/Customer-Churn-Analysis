"""
pages/analysis.py — Step 2: AI Dataset Analysis
Sub-steps: 2.0 Quality Report | 2.1 Dataset Detection | 2.2 Target Detection | 2.3 Feature Selection
"""

import pandas as pd
import streamlit as st
import plotly.express as px

from utils.styles import page_header, section_header, kpi_card, tag_chip, alert_box
from utils.charts import correlation_heatmap
from preprocessing.data_analyzer import DatasetAnalyzer
import config


def render() -> None:
    df = st.session_state.get("uploaded_df")
    if df is None:
        st.warning("⚠️ Please upload a dataset first.")
        if st.button("← Back to Upload"):
            st.session_state["current_step"] = "upload"
            st.rerun()
        return

    page_header(
        "🤖 AI Dataset Analysis",
        "Automated intelligent analysis of your dataset — column types, quality scoring, and target detection.",
    )

    # ── Run Analyzer (cached by dataset shape) ────────────────────────────────
    cache_key = f"analysis_{id(df)}_{df.shape}"
    if cache_key not in st.session_state:
        with st.spinner("🧠 Running AI analysis…"):
            analyzer = DatasetAnalyzer(df)
            report   = analyzer.run()
            st.session_state["analysis_report"] = report
            st.session_state[cache_key]          = True
    else:
        report = st.session_state.get("analysis_report", {})

    col_info = report.get("columns", {})

    # ═══════════════════════════════════════════════════════════════════════════
    # SECTION 2.0 — DATA QUALITY REPORT
    # ═══════════════════════════════════════════════════════════════════════════
    dq_score = report.get("dq_score", 0.0)
    miss_info = report.get("missing", {})
    dup_info  = report.get("duplicates", {})

    dq_color   = "#34d399" if dq_score >= 75 else ("#f59e0b" if dq_score >= 50 else "#ef4444")
    dq_verdict = "Excellent" if dq_score >= 85 else ("Good" if dq_score >= 70 else ("Fair" if dq_score >= 50 else "Poor"))

    _ = st.markdown("<br>", unsafe_allow_html=True)
    section_header("📋 Data Quality Report", "")

    left, right = st.columns([1, 3])
    with left:
        _ = st.markdown(f"""
        <div class='dq-score-card'>
            <div class='dq-score-value' style='color:{dq_color}'>{dq_score:.0f}</div>
            <div style='font-size:0.85rem;color:#9ca3af;margin-top:2px'>/ 100</div>
            <div style='font-size:1.1rem;font-weight:700;color:{dq_color};margin-top:8px'>{dq_verdict}</div>
            <div class='dq-score-label'>Data Quality Score</div>
        </div>""", unsafe_allow_html=True)

    with right:
        # Column type breakdown
        type_counts = {}
        for col, info in col_info.items():
            t = info.get("col_type", "unknown")
            type_counts[t] = type_counts.get(t, 0) + 1

        tc1, tc2, tc3, tc4 = st.columns(4)
        type_display = [
            (tc1, "🔢", "Numerical",   "numerical"),
            (tc2, "🏷️", "Categorical", "categorical"),
            (tc3, "📅", "Date",        "date"),
            (tc4, "✅", "Boolean",     "boolean"),
        ]
        for col_w, icon, label, key in type_display:
            count = type_counts.get(key, 0)
            with col_w:
                _ = st.markdown(kpi_card(str(count), label, icon), unsafe_allow_html=True)

        tc5, tc6, tc7, tc8 = st.columns(4)
        type_display2 = [
            (tc5, "🆔", "ID Columns",       "id"),
            (tc6, "⚠️", "Constant Cols",    "constant"),
            (tc7, "❓", "Missing Cells",    None),
            (tc8, "🔁", "Duplicate Rows",   None),
        ]
        for col_w, icon, label, key in type_display2:
            if key:
                count = type_counts.get(key, 0)
            elif label == "Missing Cells":
                count = miss_info.get("total_missing_cells", 0)
            else:
                count = dup_info.get("duplicate_rows", 0)
            color = "red" if (count > 0 and key in ("constant",)) else "default"
            with col_w:
                _ = st.markdown(kpi_card(f"{count:,}", label, icon, color=color), unsafe_allow_html=True)

    # Column Summary Table
    _ = st.markdown("<br>", unsafe_allow_html=True)
    section_header("🗂️ Column Analysis", "")

    TYPE_ICONS = {
        "numerical": "🔢", "categorical": "🏷️", "date": "📅",
        "boolean": "✅", "id": "🆔", "constant": "⚠️", "unknown": "❓",
    }
    summary_rows = []
    for col, info in col_info.items():
        t = info.get("col_type", "unknown")
        summary_rows.append({
            "Column":       col,
            "Type":         f"{TYPE_ICONS.get(t,'')} {t.title()}",
            "Data Type":    info.get("dtype", ""),
            "Unique Values":info.get("n_unique", 0),
            "Missing":      f"{info.get('n_missing',0)} ({info.get('pct_missing',0):.1f}%)",
        })
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, height=260)

    # Highly Correlated Pairs
    corr_info = report.get("correlation", {})
    high_pairs = corr_info.get("high_corr_pairs", [])
    if high_pairs:
        section_header("🔗 Highly Correlated Feature Pairs", "")
        pairs_df = pd.DataFrame(high_pairs)
        st.dataframe(pairs_df, use_container_width=True)
        _ = st.markdown(f"""
        <div class='warning-box'>
            ⚠️ {len(high_pairs)} highly correlated pair(s) detected (≥ {int(config.HIGH_CORR_THRESHOLD*100)}%).
            Consider excluding one column from each pair to reduce redundancy.
        </div>""", unsafe_allow_html=True)

    # Correlation Heatmap
    section_header("🌡️ Correlation Heatmap", "")
    fig = correlation_heatmap(df)
    st.plotly_chart(fig, use_container_width=True)

    _ = st.markdown("<hr>", unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════════════════════
    # SECTION 2.1 — INTELLIGENT DATASET TYPE DETECTION
    # ═══════════════════════════════════════════════════════════════════════════
    section_header("🧠 Intelligent Dataset Type Detection", "")

    ds_type_info = report.get("dataset_type", {})
    detected     = ds_type_info.get("detected_type", "Generic Customer Dataset")
    confidence   = ds_type_info.get("confidence", "Low")
    conf_pct     = ds_type_info.get("confidence_pct", 20)
    scores       = ds_type_info.get("scores", {})

    conf_color = {"High": "#34d399", "Medium": "#f59e0b", "Low": "#ef4444"}.get(confidence, "#9ca3af")

    dt1, dt2 = st.columns([3, 2])
    with dt1:
        _ = st.markdown(f"""
        <div class='glass'>
            <div style='font-size:1.4rem;font-weight:800;color:#c7d2fe;margin-bottom:6px'>
                🎯 {detected}
            </div>
            <div style='display:flex;align-items:center;gap:10px;margin-bottom:12px'>
                <span style='font-size:0.85rem;color:#9ca3af'>Detection Confidence:</span>
                <span style='font-weight:700;color:{conf_color}'>{confidence} ({conf_pct}%)</span>
            </div>
            <div class='progress-container'>
                <div class='progress-fill' style='width:{conf_pct}%'></div>
            </div>
        </div>""", unsafe_allow_html=True)

    with dt2:
        # Business problem mapping
        business_problem = {
            "Telecom Customer Dataset": "Customer Churn",
            "Banking / Financial Dataset": "Customer Churn / Default Risk",
            "SaaS / Subscription Dataset": "Subscription Cancellation",
            "Retail Customer Dataset": "Customer Retention",
            "Membership Dataset": "Membership Lapse",
            "HR / Employee Dataset": "Employee Attrition",
        }.get(detected, "Customer Churn")

        _ = st.markdown(f"""
        <div class='glass'>
            <div style='font-size:0.78rem;color:#6b7280;text-transform:uppercase;letter-spacing:0.06em'>
                Possible Business Problem
            </div>
            <div style='font-size:1.2rem;font-weight:700;color:#c7d2fe;margin:8px 0'>
                📊 {business_problem}
            </div>
            <div style='font-size:0.82rem;color:#64748b'>
                Based on detected column patterns
            </div>
        </div>""", unsafe_allow_html=True)

    # Manual override if confidence is low
    if confidence == "Low":
        _ = st.markdown("""
        <div class='warning-box'>
            Low confidence in automatic detection.
            Please select your business problem type below.
        </div>""", unsafe_allow_html=True)
        selected_problem = st.selectbox(
            "Select Business Problem Type",
            config.BUSINESS_PROBLEMS,
            index=0,
        )
        st.session_state["business_problem"] = selected_problem
    else:
        st.session_state["business_problem"] = business_problem

    _ = st.markdown("<hr>", unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════════════════════
    # SECTION 2.2 — TARGET COLUMN DETECTION
    # ═══════════════════════════════════════════════════════════════════════════
    section_header("🎯 Target Column Detection", "")

    target_suggestions = report.get("target_suggestions", [])
    col_names          = list(df.columns)

    if target_suggestions:
        top    = target_suggestions[0]
        top_col = top["column"]
        top_score = top["score"]
        top_reason = top.get("reason", "")
        top_vals   = top.get("unique_vals", [])

        _ = st.markdown(f"""
        <div class='alert-info'>
            <div style='font-weight:700;font-size:1.05rem'>
                🎯 Auto-detected Target Column: <code style='background:rgba(99,102,241,0.2);
                padding:2px 8px;border-radius:6px'>{top_col}</code>
            </div>
            <div style='margin-top:6px;font-size:0.85rem;color:#a5b4fc'>
                Match reason: {top_reason} &nbsp;|&nbsp; Unique values: {top_vals}
            </div>
        </div>""", unsafe_allow_html=True)

        default_idx = col_names.index(top_col) if top_col in col_names else 0
        target_col  = st.selectbox(
            "Confirm or change the target column:",
            col_names,
            index=default_idx,
            key="target_col_select",
        )
    else:
        _ = st.markdown("""
        <div class='warning-box'>
            Could not auto-detect a target column. Please select it manually.
        </div>""", unsafe_allow_html=True)
        target_col = st.selectbox(
            "Select the target (churn) column:",
            col_names,
            key="target_col_select",
        )

    if target_col:
        # Show target distribution
        vc = df[target_col].value_counts()
        t_col1, t_col2 = st.columns(2)
        with t_col1:
            st.markdown(f"**Target Distribution for `{target_col}`:**")
            dist_df = vc.reset_index()
            dist_df.columns = ["Category", "Count"]
            dist_df["Percentage"] = (dist_df["Count"] / len(df) * 100).round(2)
            st.dataframe(dist_df, use_container_width=True, hide_index=True)
        with t_col2:
            fig_pie = px.pie(
                dist_df, names="Category", values="Count",
                color_discrete_sequence=["#6366f1", "#f87171", "#34d399", "#f59e0b"],
                hole=0.5,
            )
            fig_pie.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e8f0", height=220, margin=dict(l=10, r=10, t=10, b=10),
                showlegend=True,
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        st.session_state["target_col"] = target_col

    _ = st.markdown("<hr>", unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════════════════════
    # SECTION 2.3 — FEATURE SELECTION
    # ═══════════════════════════════════════════════════════════════════════════
    section_header("🧹 Feature Selection", "")

    # Auto-detected ID/PII columns
    id_cols    = report.get("id_columns", [])
    const_cols = [c for c, i in col_info.items() if i.get("col_type") == "constant"]

    auto_exclude = list(set(id_cols + const_cols))
    auto_exclude = [c for c in auto_exclude if c != target_col]

    _ = st.markdown(f"""
    <div class='insight-box'>
        <b>Auto-excluded columns</b> (ID, PII, or constant):&nbsp;
        {''.join(tag_chip(c, 'red') for c in auto_exclude) if auto_exclude else '<em>None detected</em>'}
    </div>""", unsafe_allow_html=True)

    # Manual exclusion
    available_features = [c for c in col_names if c != target_col and c not in auto_exclude]
    manual_exclude = st.multiselect(
        "Manually exclude additional columns (optional):",
        available_features,
        default=[],
        key="manual_exclude_select",
        help="Remove columns you don't want used in training (e.g., columns with data leakage).",
    )

    all_excluded = list(set(auto_exclude + manual_exclude))
    features_to_use = [c for c in col_names if c != target_col and c not in all_excluded]

    _ = st.markdown(f"""
    <div class='rec-box'>
        ✅ <b>{len(features_to_use)}</b> feature columns will be used for training.
        <br>🚫 <b>{len(all_excluded)}</b> column(s) excluded: {', '.join(all_excluded) or 'None'}
    </div>""", unsafe_allow_html=True)

    st.session_state["features_to_use"]  = features_to_use
    st.session_state["excluded_cols"]    = all_excluded
    st.session_state["step_analysis"]    = True

    # ── Proceed Button ─────────────────────────────────────────────────────────
    _ = st.markdown("<br>", unsafe_allow_html=True)
    if not st.session_state.get("target_col"):
        st.warning("Please select a target column to continue.")
        return

    col_btn, col_tip = st.columns([1, 3])
    with col_btn:
        if st.button("🧪 Proceed to Model Studio →", type="primary", use_container_width=True):
            st.session_state["current_step"] = "model_studio"
            st.rerun()
    with col_tip:
        _ = st.markdown("""
        <div class='insight-box' style='margin-top:8px'>
            Next: Choose to train a new AutoML model or load an existing model from the library.
        </div>""", unsafe_allow_html=True)
